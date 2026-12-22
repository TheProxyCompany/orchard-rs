use base64::{engine::general_purpose::STANDARD, Engine as _};

use super::FRAME_SAMPLES;
use crate::{Error, Result};

pub(super) fn decode_frame(encoded: Option<&str>) -> Result<Vec<f32>> {
    let encoded = encoded.ok_or_else(|| Error::Other("Duplex audio has no PCM payload".into()))?;
    if encoded.len() > FRAME_SAMPLES * 8 {
        return Err(Error::Other(
            "Duplex PCM payload exceeds its frame bound".into(),
        ));
    }
    let bytes = STANDARD
        .decode(encoded)
        .map_err(|error| Error::Other(format!("Invalid duplex PCM: {error}")))?;
    if bytes.len() != FRAME_SAMPLES * 4 {
        return Err(Error::Other(
            "PIE duplex PCM frame must contain 1920 float32 samples".into(),
        ));
    }
    let samples: Vec<_> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect();
    if samples.iter().any(|sample| !sample.is_finite()) {
        return Err(Error::Other("PIE duplex PCM is not finite".into()));
    }
    Ok(samples)
}
