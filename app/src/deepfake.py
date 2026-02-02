import librosa
import os
import tensorflow as tf
import logging
import soundfile as sf
import numpy as np

logger = logging.getLogger(__name__)

# ========== LOAD MODEL ONCE AT STARTUP ==========
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "artifact/ann_human_or_bot")

logger.info(f"🔥 Loading TensorFlow model from: {MODEL_PATH}")

try:
    deepfake_model = tf.saved_model.load(MODEL_PATH)
    infer = deepfake_model.signatures["serving_default"]
    logger.info("✅ Model loaded successfully!")
except Exception as e:
    logger.error(f"❌ Failed to load model: {e}")
    deepfake_model = None
    infer = None

# ========== CONFIG ==========
MAX_AUDIO_SECONDS = 10  # Increased to 10 seconds for better accuracy
TARGET_SR = 16000

def load_wav_16k_mono_fast(filename):
    """
    Fast audio loading with multiple fallback strategies
    Optimized for speed while maintaining accuracy
    """
    try:
        # Strategy 1: Try soundfile first (FASTEST)
        try:
            audio, sr = sf.read(filename, dtype='float32')
            
            # Convert stereo to mono
            if len(audio.shape) > 1:
                audio = audio.mean(axis=1)
            
            # Resample if needed (soundfile doesn't do this)
            if sr != TARGET_SR:
                audio = librosa.resample(audio, orig_sr=sr, target_sr=TARGET_SR)
            
            # Limit duration
            max_samples = TARGET_SR * MAX_AUDIO_SECONDS
            if len(audio) > max_samples:
                audio = audio[:max_samples]
            
            logger.info(f"✅ Loaded audio: {len(audio)} samples @ {TARGET_SR}Hz")
            return audio
            
        except Exception as sf_error:
            logger.warning(f"⚠️ soundfile failed: {sf_error}, trying librosa...")
            
            # Strategy 2: Fallback to librosa (SLOWER but more compatible)
            audio, _ = librosa.load(
                filename,
                sr=TARGET_SR,
                mono=True,
                duration=MAX_AUDIO_SECONDS,
                res_type='kaiser_fast'  # Faster resampling
            )
            
            logger.info(f"✅ Loaded audio via librosa: {len(audio)} samples")
            return audio
            
    except Exception as e:
        logger.error(f"❌ Audio loading failed: {e}")
        return None

def infa_deepfake(audio_path):
    """
    Run deepfake detection inference
    
    Args:
        audio_path: Path to audio file (mp3, wav, etc.)
        
    Returns:
        tuple: (status, message)
            status: 1 for success, 0 for error
            message: "REAL" or "FAKE" for success, error message for failure
    """
    
    # Check if model is loaded
    if infer is None or deepfake_model is None:
        logger.error("❌ Model not loaded")
        return 0, "MODEL_NOT_LOADED"
    
    try:
        logger.info(f"🎵 Processing: {audio_path}")
        
        # Load audio (optimized)
        audio = load_wav_16k_mono_fast(audio_path)
        
        if audio is None or len(audio) == 0:
            logger.error("❌ Invalid or empty audio")
            return 0, "INVALID_AUDIO"
        
        # Ensure audio is not too short
        if len(audio) < TARGET_SR * 0.5:  # At least 0.5 seconds
            logger.warning("⚠️ Audio too short (< 0.5s)")
            return 0, "AUDIO_TOO_SHORT"
        
        # Convert to tensor
        input_tensor = tf.convert_to_tensor(audio, dtype=tf.float32)
        
        # Run inference
        logger.info("🔮 Running model inference...")
        output = infer(input_tensor)
        predictions = output[list(output.keys())[0]]
        
        # Get prediction
        classes = ["FAKE", "REAL"]
        predicted_class = int(tf.argmax(predictions, axis=-1))
        result = classes[predicted_class]
        
        # Get confidence score
        confidence = float(tf.nn.softmax(predictions)[0][predicted_class])
        
        logger.info(f"✅ Prediction: {result} (confidence: {confidence:.2f})")
        
        return 1, result
        
    except Exception as e:
        logger.error(f"❌ Inference error: {e}")
        return 0, f"ERROR: {str(e)}"