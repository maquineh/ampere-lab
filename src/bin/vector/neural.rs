use super::*;
use ort::{session::Session, value::Tensor};
use std::sync::{Mutex, OnceLock};
use tokenizers::{Tokenizer, TruncationParams};
struct Encoder {
    session: Mutex<Session>,
    tok: Tokenizer,
    types: bool,
}
static ENCODER: OnceLock<Encoder> = OnceLock::new();
pub(super) fn init(file: &str, tokenizer: &str, cuda: bool) -> R<()> {
    let lib = std::env::var("ORT_DYLIB_PATH")?;
    if !std::path::Path::new(&lib).is_absolute() || !std::path::Path::new(&lib).is_file() {
        return Err("ORT_DYLIB_PATH must point to a trusted absolute runtime library".into());
    }
    ort::init_from(lib).commit()?;
    let mut tok = Tokenizer::from_file(tokenizer).map_err(|e| e.to_string())?;
    tok.with_padding(None);
    tok.with_truncation(Some(TruncationParams {
        max_length: 128,
        ..Default::default()
    }))
    .map_err(|e| e.to_string())?;
    let builder = Session::builder()?.with_intra_threads(2)?;
    #[cfg(not(feature = "onnx-cuda"))]
    if cuda {
        return Err("enable onnx-cuda".into());
    }
    #[cfg(feature = "onnx-cuda")]
    let builder = if cuda {
        use ort::execution_providers::CUDAExecutionProvider;
        let cuda_builder = builder.with_execution_providers([CUDAExecutionProvider::default()
            .with_device_id(0)
            .with_memory_limit(2 << 30)
            .build()
            .error_on_failure()])?; // ORT may assign auxiliary shape operators to the CPU.
        if std::env::var("AMPERE_ONNX_STRICT").as_deref() == Ok("1") {
            cuda_builder.with_config_entry("session.disable_cpu_ep_fallback", "1")?
        } else {
            cuda_builder
        }
    } else {
        builder
    };
    let session = builder.commit_from_file(file)?;
    let types = session.inputs.iter().any(|i| i.name == "token_type_ids");
    ENCODER
        .set(Encoder {
            session: Mutex::new(session),
            tok,
            types,
        })
        .map_err(|_| "encoder already loaded")?;
    let probe = encode("ampere")?.ok_or("missing encoder")?;
    eprintln!(
        "ONNX ready: dimension {}, CUDA requested={cuda}",
        probe.len()
    );
    Ok(())
}
pub(super) fn encode(text: &str) -> R<Option<Vec32>> {
    let Some(e) = ENCODER.get() else {
        return Ok(None);
    };
    let enc = e.tok.encode(text, true).map_err(|e| e.to_string())?;
    let n = enc.len();
    if n == 0 || n > 128 {
        return Err("invalid token count".into());
    }
    let tensor =
        |v: &[u32]| Tensor::from_array(([1, n], v.iter().map(|&i| i as i64).collect::<Vec<_>>()));
    let mut inputs = ort::inputs! {"input_ids"=>tensor(enc.get_ids())?,"attention_mask"=>tensor(enc.get_attention_mask())?};
    if e.types {
        inputs.push(("token_type_ids".into(), tensor(enc.get_type_ids())?.into()))
    }
    let mut session = e.session.lock().map_err(|_| "encoder unavailable")?;
    let outputs = session.run(inputs)?;
    let value = outputs
        .get("last_hidden_state")
        .or_else(|| outputs.get("sentence_embedding"))
        .ok_or("expected last_hidden_state or sentence_embedding")?;
    let (shape, data) = value.try_extract_tensor::<f32>()?;
    let out = match &shape[..] {
        [1, d] if (1..=8192).contains(d) => data.to_vec(),
        [1, t, d] if *t == n as i64 && (1..=8192).contains(d) => {
            let mut sum = vec![0.; *d as usize];
            for (row, mask) in data.chunks_exact(*d as usize).zip(enc.get_attention_mask()) {
                if *mask > 0 {
                    for (s, x) in sum.iter_mut().zip(row) {
                        *s += *x;
                    }
                }
            }
            sum // L2 normalization cancels the mean's scalar divisor.
        }
        _ => return Err("invalid ONNX output shape".into()),
    };
    Ok(Some(vector(&json!(out))?))
}
