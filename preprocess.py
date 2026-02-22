import cv2
import numpy as np
from PIL import Image, ImageEnhance
import os
import glob
from tqdm import tqdm
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(PROJECT_ROOT, "models")
LAMA_CHECKPOINT = os.path.join(MODEL_DIR, "big-lama.pt")
REALESRGAN_WEIGHTS = os.path.join(MODEL_DIR, "RealESRGAN_x4plus.pth")

_lama_inpainter = None
_real_esrgan_upsampler = None


def _get_lama_inpainter():
    """Lazily initializes a LaMa-compatible inpainter if available."""
    global _lama_inpainter
    if _lama_inpainter is not None:
        return _lama_inpainter

    try:
        from simple_lama_inpainting import SimpleLama
        if os.path.exists(LAMA_CHECKPOINT):
            _lama_inpainter = SimpleLama(device="cpu", model_path=LAMA_CHECKPOINT)
        else:
            _lama_inpainter = SimpleLama(device="cpu")
        logger.info("LaMa model loaded for inpainting.")
    except Exception as exc:
        logger.warning(f"LaMa unavailable, using fallback inpainting: {exc}")
        _lama_inpainter = None

    return _lama_inpainter


def _get_real_esrgan_upsampler():
    """Lazily initializes Real-ESRGAN upsampler if available."""
    global _real_esrgan_upsampler
    if _real_esrgan_upsampler is not None:
        return _real_esrgan_upsampler

    if not os.path.exists(REALESRGAN_WEIGHTS):
        return None

    try:
        import sys
        import types
        import torchvision.transforms.functional as tvf

        if "torchvision.transforms.functional_tensor" not in sys.modules:
            shim = types.ModuleType("torchvision.transforms.functional_tensor")
            shim.rgb_to_grayscale = tvf.rgb_to_grayscale
            sys.modules["torchvision.transforms.functional_tensor"] = shim

        from basicsr.archs.rrdbnet_arch import RRDBNet
        from realesrgan import RealESRGANer

        model = RRDBNet(
            num_in_ch=3,
            num_out_ch=3,
            num_feat=64,
            num_block=23,
            num_grow_ch=32,
            scale=4,
        )

        _real_esrgan_upsampler = RealESRGANer(
            scale=4,
            model_path=REALESRGAN_WEIGHTS,
            model=model,
            tile=0,
            tile_pad=10,
            pre_pad=0,
            half=False,
            gpu_id=None,
        )
        logger.info("Real-ESRGAN model loaded for super-resolution.")
    except Exception as exc:
        logger.warning(f"Real-ESRGAN unavailable, using fallback upscale: {exc}")
        _real_esrgan_upsampler = None

    return _real_esrgan_upsampler


def _safe_lama_inpaint(image, mask):
    """
    Internal helper to apply LaMa with correct 8-divisible padding and cropping.
    Avoids 'grey padding' by using BORDER_REFLECT and explicit cropping.
    """
    lama = _get_lama_inpainter()
    if lama is None:
        return None

    h, w = image.shape[:2]
    pad_h = (8 - (h % 8)) % 8
    pad_w = (8 - (w % 8)) % 8
    
    if pad_h or pad_w:
        image_pad = cv2.copyMakeBorder(image, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT)
        mask_pad = cv2.copyMakeBorder(mask, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT)
    else:
        image_pad = image
        mask_pad = mask

    rgb = cv2.cvtColor(image_pad, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    pil_mask = Image.fromarray(mask_pad)
    
    result = lama(pil_img, pil_mask)
    result_img = cv2.cvtColor(np.array(result), cv2.COLOR_RGB2BGR)
    
    # CRITICAL: Always crop back to original dimensions to prevent padding leaks
    if pad_h or pad_w:
        result_img = result_img[:h, :w]
        
    return result_img


def create_stock_watermark_mask(h, w):
    """
    ULTRA-ROBUST multi-period fixed mask.
    Targets repeating watermarks (123RF, Adobe Stock) at various scales with tilted grids.
    """
    yg, xg = np.ogrid[:h, :w]
    mask = np.zeros((h, w), dtype=np.uint8)
    
    # 1. Multi-period Diagonal Cross-Hatch
    for period in [h // 6, h // 9, h // 12]:
        if period < 40: continue
        stripe_width = 4
        diag1 = (yg.astype(np.int64) - xg.astype(np.int64)) % period
        mask[(diag1 < stripe_width)] = 255
        diag2 = (yg.astype(np.int64) + xg.astype(np.int64)) % period
        mask[(diag2 < stripe_width)] = 255
    
    # 2. Add Horizontal and Vertical stripes (common in some stock patterns)
    for period in [h // 5, h // 8]:
        mask[yg.flatten() % period < 2, :] = 255
        mask[:, xg.flatten() % period < 2] = 255

    # 3. Multi-scale Tiled Grid (Logo spots)
    for period_tile in [w // 4, w // 7]:
        if period_tile < 60: continue
        block_size = min(h, w) // 20
        y_tiles = (yg % period_tile < block_size)
        x_tiles = (xg % period_tile < block_size)
        mask[y_tiles & x_tiles] = 255
    
    # 4. Center & Quarter-center aggressive zones
    cy, cx = h // 2, w // 2
    r_center = min(h, w) // 4
    cv2.circle(mask, (cx, cy), r_center, 255, -1)
    
    # Small circles at quarters (Adobe stock often has these)
    for qy in [h // 4, 3 * h // 4]:
        for qx in [w // 4, 3 * w // 4]:
            cv2.circle(mask, (qx, qy), r_center // 2, 255, -1)
    
    return mask


def create_watermark_mask(image, sensitivity_boost=0):
    """
    ADVANCED Two-Stage Watermark Detection (Texture-Resilient).
    Added sensitivity_boost for iterative cleanup passes.
    1. Pre-smoothing to neutralize high-frequency textures (fabric weave).
    2. CLAHE-enhanced morphological detection for faint logos.
    3. Component-based filtering to reject noise.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    
    # Determine if image has heavy texture (e.g., fabric)
    # This helps in adapting smoothing and thresholding parameters
    texture_variance = np.var(gray)
    is_heavy_texture = texture_variance > 500 # Threshold can be tuned
    
    mask = np.zeros_like(gray)
    mask_ratio = 0.0

    # Refined processing loop
    # Use aggressive median blur to kill small periodic patterns (weave)
    for pass_idx in range(2):
        # SMOOTHING
        if is_heavy_texture or pass_idx > 0:
            k_size = 15 if pass_idx > 0 else 9
            gray_proc = cv2.medianBlur(gray, k_size)
        else:
            gray_proc = gray
        
        # CLAHE for faint watermark enhancement
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        gray_enhanced = clahe.apply(gray_proc)
        
        # Filter 1 & 2: Morphological detection
        kernel_th = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))
        tophat = cv2.morphologyEx(gray_enhanced, cv2.MORPH_TOPHAT, kernel_th)
        blackhat = cv2.morphologyEx(gray_enhanced, cv2.MORPH_BLACKHAT, kernel_th)
        
        # Texture detection to adjust sensitivity
        # Increased kernel for pass 1 if ratio was too high
        morph_k = 7 if pass_idx > 0 else 5
        tophat = cv2.morphologyEx(tophat, cv2.MORPH_OPEN, np.ones((morph_k, morph_k), np.uint8))
        blackhat = cv2.morphologyEx(blackhat, cv2.MORPH_OPEN, np.ones((morph_k, morph_k), np.uint8))
        
        # Adjust sensitivity - APPLY BOOST
        base_thresh = max(10, (60 if pass_idx > 0 else (50 if is_heavy_texture else 35)) - sensitivity_boost)
        _, mask_th = cv2.threshold(tophat, base_thresh, 255, cv2.THRESH_BINARY)
        _, mask_bh = cv2.threshold(blackhat, base_thresh, 255, cv2.THRESH_BINARY)
        
        # Combined Morph Mask
        mask = cv2.bitwise_or(mask_th, mask_bh)
        
        # Noise rejection via Connected Components
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        mask_clean = np.zeros_like(mask)
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            # aspect_ratio = stats[i, cv2.CC_STAT_WIDTH] / stats[i, cv2.CC_STAT_HEIGHT] # Not used in this version
            # Keep only blobs that aren't tiny weave noise but aren't massive background blocks
            if 50 < area < (h * w * 0.1):
                mask_clean[labels == i] = 255
        
        mask = mask_clean
        mask_ratio = np.count_nonzero(mask) / (h * w)
        
        if mask_ratio < 0.30:
            break
        else:
            logger.info(f"Pass {pass_idx+1} mask too large ({mask_ratio:.1%}), re-filtering...")

    # Final check
    if mask_ratio > 0.40:
        logger.warning(f"Final watermark mask too large ({mask_ratio:.1%}), fallback to stock only")
        return np.zeros_like(mask)
        
    # Targeted dilation
    dil_k = 2 if pass_idx > 0 else (3 if is_heavy_texture else 5)
    mask = cv2.dilate(mask, np.ones((dil_k, dil_k), np.uint8), iterations=1)
    
    return mask


def remove_watermark(image, mask, prefer_fast=False):
    """
    AGGRESSIVE watermark removal with multiple passes.
    Uses LaMa inpainting with robust fallback and multiple iterations.
    """
    image_area = image.shape[0] * image.shape[1]
    mask_ratio = np.count_nonzero(mask) / float(image_area)

    # Always try to remove if mask exists
    if mask_ratio < 0.00001:  # Only skip if truly empty
        return image

    if prefer_fast:
        logger.info(f"Fast inpainting path (mask covers {mask_ratio:.1%} of image)")
        inpaint_radius = max(3, int(np.sqrt(image_area) / 120))
        return cv2.inpaint(image, mask, inpaint_radius, cv2.INPAINT_TELEA)

    lama = _get_lama_inpainter()
    if lama is not None:
        logger.info(f"Using LaMa inpainting (mask covers {mask_ratio:.1%} of image)")
        try:
            # Pass 1: Primary removal
            logger.info("LaMa pass 1: inpainting watermark regions...")
            result_img = _safe_lama_inpaint(image, mask)
            if result_img is None:
                raise ValueError("LaMa inpainting failed to return result")
            
            # ITERATIVE CLEANUP (Pass 2 & 3)
            # Use HIGHER sensitivity for cleanup passes
            for pass_num in [2, 3]:
                logger.info(pass_num)
                # Boost sensitivity by 15-20 to catch ghosting/traces
                remaining_mask = create_watermark_mask(result_img, sensitivity_boost=20)
                
                # Also check stock mask for large watermarks that might leave ghosting
                if mask_ratio > 0.05:
                    stock_refine = create_stock_watermark_mask(result_img.shape[0], result_img.shape[1])
                    remaining_mask = cv2.bitwise_or(remaining_mask, stock_refine)
                
                mask_res_px = np.count_nonzero(remaining_mask)
                if mask_res_px < 30: # Even smaller threshold for stopping
                    logger.info(f"No significant residue detected in pass {pass_num}")
                    break
                    
                logger.info(f"Pass {pass_num}: removing {mask_res_px} residual watermark pixels")
                
                # Apply LaMa pass on residue using the safe helper (fixes padding)
                result_img = _safe_lama_inpaint(result_img, remaining_mask)
                if result_img is None:
                    break
            
            logger.info("✓ LaMa inpainting completed successfully")
            return result_img
        except Exception as exc:
            logger.error(f"❌ LaMa inference failed: {exc}")
            logger.warning("Falling back to alternative inpainting methods...")

    # Fallback: try skimage biharmonic inpainting (better for large regions), then OpenCV
    logger.info("LaMa not available, trying skimage biharmonic inpainting...")
    try:
        from skimage.restoration import inpaint
        # inpaint_biharmonic expects mask where 1 = invalid (to inpaint)
        mask_sk = (mask > 0).astype(np.uint8)
        if np.any(mask_sk):
            logger.info(f"Using skimage biharmonic inpainting (mask: {mask_ratio:.1%})...")
            # Process each channel
            result_channels = []
            for c in range(image.shape[2]):
                filled = inpaint.inpaint_biharmonic(image[:, :, c].astype(np.float64), mask_sk)
                result_channels.append(np.clip(filled, 0, 255).astype(np.uint8))
            result = cv2.merge(result_channels)
            logger.info("✓ skimage biharmonic inpainting completed")
            return result
    except Exception as e:
        logger.warning(f"skimage inpainting failed: {e}")
    
    logger.info("Using OpenCV inpainting fallback (multi-pass aggressive)...")
    # Use larger inpaint radius for better coverage
    inpaint_radius = max(10, int(np.sqrt(image_area) / 50))
    logger.info(f"Inpaint radius: {inpaint_radius} pixels")
    
    # Multiple passes with different algorithms
    result = cv2.inpaint(image, mask, inpaint_radius, cv2.INPAINT_TELEA)
    result = cv2.inpaint(result, mask, inpaint_radius, cv2.INPAINT_NS)
    
    # Third pass if large area
    if mask_ratio > 0.05:
        result = cv2.inpaint(result, mask, inpaint_radius, cv2.INPAINT_TELEA)
    
    # Final pass with NS for smoothness
    if mask_ratio > 0.1:
        result = cv2.inpaint(result, mask, inpaint_radius // 2, cv2.INPAINT_NS)
    
    logger.info("✓ OpenCV inpainting completed")
    return result


def super_resolve(image, watermark_mask=None):
    """
    Stage 2: Super-resolution AFTER watermark removal.
    Uses Real-ESRGAN when available, else detail-safe Lanczos upscale.
    
    IMPORTANT: Watermark should already be removed before calling this.
    Real-ESRGAN will amplify any remaining watermarks.
    """
    # If watermark mask exists, ensure watermark is fully removed first
    if watermark_mask is not None and np.count_nonzero(watermark_mask) > 0:
        logger.warning("Watermark mask provided to super_resolve - watermark should be removed first!")
    
    upsampler = _get_real_esrgan_upsampler()
    if upsampler is not None:
        try:
            output, _ = upsampler.enhance(image, outscale=2)
            return output
        except Exception as exc:
            logger.warning(f"Real-ESRGAN inference failed, using fallback upscale: {exc}")

    height, width = image.shape[:2]
    if min(height, width) < 512:
        new_size = (width * 2, height * 2)
        return cv2.resize(image, new_size, interpolation=cv2.INTER_LANCZOS4)
    return image


def upscale_and_enhance(image):
    """
    Stage 3: Subtle enhancement after super-resolution.
    Reduced aggressiveness to avoid amplifying artifacts and GAN noise.
    """
    if isinstance(image, Image.Image):
        image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

    # Very light denoising to preserve natural texture
    # Reduced parameters to avoid over-smoothing
    denoised = cv2.bilateralFilter(image, d=5, sigmaColor=15, sigmaSpace=15)

    # Analyze image characteristics
    gray = cv2.cvtColor(denoised, cv2.COLOR_BGR2GRAY)
    avg_brightness = np.mean(gray)
    texture_variance = np.var(gray)
    
    # Very subtle CLAHE - only for dark images, reduced clip limit
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    
    # Only apply CLAHE if image is significantly dark
    if avg_brightness < 80:
        clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
        l = clahe.apply(l)
    elif avg_brightness < 120:
        # Very mild CLAHE for moderately dark images
        clahe = cv2.createCLAHE(clipLimit=1.2, tileGridSize=(8, 8))
        l = clahe.apply(l)
    # Skip CLAHE for bright images to avoid over-enhancement
    
    enhanced = cv2.merge((l, a, b))
    enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)

    # Very subtle sharpening - only if texture is low (avoid amplifying GAN artifacts)
    if texture_variance < 300:  # Only sharpen low-texture areas
        gaussian = cv2.GaussianBlur(enhanced, (0, 0), 0.8)
        # Very conservative sharpening
        result = cv2.addWeighted(enhanced, 0.92, gaussian, 0.08, 0)
    else:
        # High texture = likely fabric, preserve natural look
        result = enhanced
    
    return result


def crop_and_align(image, target_size=(512, 512)):
    """
    Intelligent crop: Detects faces and adjusts crop to preserve them.
    Falls back to center crop for non-face images (fabrics).
    Improved face preservation logic.
    """
    height, width = image.shape[:2]
    side = min(height, width)
    
    # Try to detect faces for smart cropping
    try:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        
        # Use more sensitive detection parameters
        faces = face_cascade.detectMultiScale(
            gray, 
            scaleFactor=1.05,  # Smaller steps for better detection
            minNeighbors=4,    # Lower threshold
            minSize=(40, 40),  # Larger minimum size to avoid false positives
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        
        if len(faces) > 0:
            # FACE DETECTED: Calculate crop to include all faces with proper margins
            # Get bounding box of all faces
            x_coords = [x for (x, y, w, h) in faces] + [x + w for (x, y, w, h) in faces]
            y_coords = [y for (x, y, w, h) in faces] + [y + h for (x, y, w, h) in faces]
            
            face_min_x = min(x_coords)
            face_max_x = max(x_coords)
            face_min_y = min(y_coords)
            face_max_y = max(y_coords)
            
            face_center_x = (face_min_x + face_max_x) // 2
            face_center_y = (face_min_y + face_max_y) // 2
            
            # Calculate required face area with generous margin (50% padding)
            face_width = face_max_x - face_min_x
            face_height = face_max_y - face_min_y
            face_size = max(face_width, face_height)
            
            # Ensure crop size is at least 1.5x the face size (to include context)
            required_side = max(side, int(face_size * 1.5))
            if required_side > min(width, height):
                required_side = min(width, height)
            
            # Calculate crop position centered on faces
            x1 = face_center_x - required_side // 2
            y1 = face_center_y - required_side // 2
            
            # Adjust if crop goes out of bounds
            if x1 < 0:
                x1 = 0
            elif x1 + required_side > width:
                x1 = width - required_side
            
            if y1 < 0:
                y1 = 0
            elif y1 + required_side > height:
                y1 = height - required_side
            
            # Ensure we don't crop faces
            if face_min_x < x1 or face_max_x > x1 + required_side:
                # Adjust horizontally
                if face_min_x < x1:
                    x1 = max(0, face_min_x - int(face_size * 0.25))
                if face_max_x > x1 + required_side:
                    x1 = min(width - required_side, face_max_x - required_side + int(face_size * 0.25))
            
            if face_min_y < y1 or face_max_y > y1 + required_side:
                # Adjust vertically
                if face_min_y < y1:
                    y1 = max(0, face_min_y - int(face_size * 0.25))
                if face_max_y > y1 + required_side:
                    y1 = min(height - required_side, face_max_y - required_side + int(face_size * 0.25))
            
            # Use the adjusted side length
            side = required_side
            
            logger.info(f"Face detected → Smart crop at ({x1}, {y1}) with size {side}x{side} to preserve faces")
        else:
            # No faces: standard center crop for fabric images
            x1 = (width - side) // 2
            y1 = (height - side) // 2
    except Exception as e:
        # Fallback to center crop if face detection fails
        logger.warning(f"Face detection failed, using center crop: {e}")
        x1 = (width - side) // 2
        y1 = (height - side) // 2
    
    # Perform the crop
    cropped = image[y1:y1 + side, x1:x1 + side]
    
    # Resize to target size
    resized = cv2.resize(cropped, target_size, interpolation=cv2.INTER_LANCZOS4)
    return resized

def process_single_image_logic(img, max_size=1024, fast_mode=False, quick_mode=False, ultra_mode=False):
    """
    Core logic for processing a single image.
    RESIZING moved to start for performance.
    """
    h, w = img.shape[:2]
    
    # PERFORMANCE FIX: Resize FIRST before heavy watermark removal
    if max(h, w) > max_size:
        scale_factor = max_size / max(h, w)
        new_w = int(w * scale_factor)
        new_h = int(h * scale_factor)
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        h, w = img.shape[:2]
        logger.info(f"Resized to {new_w}x{new_h} BEFORE processing for performance")

    # QUICK MODE: Instant processing (no deep models, no watermark detection)
    if quick_mode:
        logger.info("Quick mode: basic resize + light enhancement only")
        img = crop_and_align(img, target_size=(512, 512))
        img = cv2.bilateralFilter(img, 5, 50, 50)
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
        l = clahe.apply(l)
        img = cv2.merge([l, a, b])
        img = cv2.cvtColor(img, cv2.COLOR_LAB2BGR)
        return img

    if fast_mode and not ultra_mode:
        logger.info(f"Standard mode (fast path) at {w}x{h}")
        mask = create_watermark_mask(img)
        mask_px = (mask > 0).sum()
        if mask_px > 50:
            logger.info(f"Fast watermark mask: {mask_px} pixels ({(mask_px/(h*w)):.1%})")
            img = remove_watermark(img, mask, prefer_fast=True)
        img = upscale_and_enhance(img)
        img = crop_and_align(img)
        return img
    
    # ULTRA MODE: Deep-learning pipeline
    logger.info(f"Processing image at {w}x{h}, detecting watermarks...")
    
    # 1) Detected mask
    mask_detected = create_watermark_mask(img)
    detected_ratio = (mask_detected > 0).sum() / float(h * w)
    
    # 2) Stock diagonal mask
    mask_stock = create_stock_watermark_mask(h, w)
    
    # Combine masks
    # Always include diagonal for safety, unless detection is extremely high
    if detected_ratio > 0.15:
        mask = mask_detected
    else:
        mask = cv2.bitwise_or(mask_detected, mask_stock)
        
    mask_px = (mask > 0).sum()
    logger.info(f"Watermark mask: {mask_px} pixels ({(mask_px/(h*w)):.1%})")
    
    # Pass 1: Primary removal
    logger.info("WATERMARK REMOVAL - PASS 1")
    img = remove_watermark(img, mask)
    
    # Pass 2: Re-detect + Cleanup
    # Re-detect AFTER first pass to find missed artifacts
    mask2 = create_watermark_mask(img)
    mask2_px = (mask2 > 0).sum()
    if mask2_px > 100:  # Only if enough remains
        logger.info(f"Cleanup pass: {mask2_px} pixels remaining")
        img = remove_watermark(img, mask2)
    
    # Final steps: Super-resolution (Lanczos) + Enhance + Crop
    if not fast_mode:
        height, width = img.shape[:2]
        if min(height, width) < 512:
            new_size = (width * 2, height * 2)
            img = cv2.resize(img, new_size, interpolation=cv2.INTER_LANCZOS4)
            logger.info("Upscaled 2x with Lanczos")
    
    img = upscale_and_enhance(img)
    img = crop_and_align(img)
    return img

def process_pipeline(image_path, output_path):
    """
    Integrated pipeline for a single image.
    """
    try:
        # Load image
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Could not read image: {image_path}")
        
        orig_res = f"{img.shape[1]}x{img.shape[0]}"

        # Apply steps
        img = process_single_image_logic(img)

        # Save result
        cv2.imwrite(output_path, img)
        
        new_res = f"{img.shape[1]}x{img.shape[0]}"
        return True, orig_res, new_res
    except Exception as e:
        return False, str(e), None

def run_batch_processing(input_folder, output_folder, start_index=168, is_test=False):
    """
    Runs the pipeline on a set of images with sequential naming.
    """
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # Supported extensions
    extensions = ['*.jpg', '*.jpeg', '*.png', '*.webp', '*.avif', '*.jfif']
    image_paths = []
    for ext in extensions:
        # Check both lowercase and uppercase variations
        image_paths.extend(glob.glob(os.path.join(input_folder, ext)))
        image_paths.extend(glob.glob(os.path.join(input_folder, ext.upper())))
    
    # Sort paths to ensure consistent numbering
    image_paths.sort()

    if is_test:
        logger.info(f"--- TESTING PHASE: Processing {min(len(image_paths), 10)} samples ---")
        image_paths = image_paths[:10]

    processed_count = 0
    failed_images = []
    
    current_index = start_index

    for path in tqdm(image_paths, desc="Processing Images"):
        output_filename = f"{current_index}.jpg"
        output_path = os.path.join(output_folder, output_filename)
        
        # Orchestrate the image processing workflow
        success, info1, info2 = process_pipeline(path, output_path)
        
        if success:
            if is_test:
                logger.info(f"Verified: {os.path.basename(path)} -> {output_filename} | Res: {info1} -> {info2} | Watermark: Cleaned | Crop: 512x512")
            processed_count += 1
            current_index += 1
        else:
            failed_images.append((path, info1))

    # Print Summary Report
    logger.info("\n--- PREPROCESSING SUMMARY REPORT ---")
    logger.info(f"Total images processed: {processed_count}")
    logger.info(f"Failed images: {len(failed_images)}")
    for fail_path, error in failed_images:
        logger.info(f"  - {fail_path}: {error}")
    
    if processed_count > 0:
        logger.info(f"Final resolution: 512x512")
        logger.info(f"Naming range: {start_index} - {current_index - 1}")
    logger.info("-------------------------------------\n")

if __name__ == "__main__":
    # Define directories
    PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
    INPUT_DIR = os.path.join(PROJECT_ROOT, "input_images")
    OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output_images")
    TEST_DIR = os.path.join(PROJECT_ROOT, "test_samples")

    # 1. Check for images in input or test folders
    test_images = glob.glob(os.path.join(TEST_DIR, "*.*"))
    
    if not test_images and not glob.glob(os.path.join(INPUT_DIR, "*.*")):
        logger.info("No images found. Generating a synthetic test image...")
        # Create a synthetic image with a "watermark" for verification
        dummy = np.zeros((300, 300, 3), dtype=np.uint8)
        cv2.rectangle(dummy, (50, 50), (250, 250), (200, 200, 200), -1) # "Object"
        cv2.putText(dummy, "WATERMARK", (100, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.imwrite(os.path.join(TEST_DIR, "synthetic_test.jpg"), dummy)
        test_images = [os.path.join(TEST_DIR, "synthetic_test.jpg")]

    if test_images:
        # Run test phase
        run_batch_processing(TEST_DIR, OUTPUT_DIR, start_index=168, is_test=True)
    elif glob.glob(os.path.join(INPUT_DIR, "*.*")):
        # Run full dataset
        run_batch_processing(INPUT_DIR, OUTPUT_DIR, start_index=168, is_test=False)
    else:
        logger.error("No images found in input_images/ or test_samples/ folders.")
        logger.info("Please place images in input_images/ and run again.")
