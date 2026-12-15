//! End-to-end text embed for an `hf:` entry whose ONNX names are not the BERT defaults.

#![cfg(scm_ort_backend)]

use std::fs;

use scm_core::Pooling;
use scm_encoders::{Snapshot, StConfigs, entry_from_snapshot, load_encoder};

fn toy_onnx() -> Vec<u8> {
    const HEX: &str = "08084202100d3aa8021208746f792d746578740a230a09746f6b656e5f69647312056964735f662204436173742a090a02746f1801a001020a240a096174746e5f6d61736b12066d61736b5f662204436173742a090a02746f1801a001020a1c0a056964735f660a066d61736b5f6612067363616c656422034d756c2a14080110074204617865734a0802000000000000000a270a067363616c65640a0461786573120c746f6b656e5f7374617465732209556e73717565657a655a230a09746f6b656e5f69647312160a14080712100a07120562617463680a0512037365715a230a096174746e5f6d61736b12160a14080712100a07120562617463680a051203736571622a0a0c746f6b656e5f737461746573121a0a18080112140a07120562617463680a0512037365710a020801";
    (0..HEX.len())
        .step_by(2)
        .map(|index| u8::from_str_radix(&HEX[index..index + 2], 16).unwrap())
        .collect()
}

const TOKENIZER: &str = r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[{"id":0,"content":"[PAD]","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}],"normalizer":null,"pre_tokenizer":{"type":"WhitespaceSplit"},"post_processor":null,"decoder":null,"model":{"type":"WordLevel","unk_token":"[UNK]","vocab":{"[PAD]":0,"[UNK]":1,"hello":2,"world":6}}}"#;

fn spec(pooling: &str) -> scm_core::EncoderSpec {
    let onnx = toy_onnx();
    let paths = [
        "tokenizer.json",
        "1_Pooling/config.json",
        "config.json",
        "onnx/model.onnx",
    ]
    .map(str::to_string);
    entry_from_snapshot(&Snapshot {
        repo: "org/toy",
        revision: "0123456789abcdef0123456789abcdef01234567",
        license: "apache-2.0",
        gated: false,
        paths: &paths,
        configs: StConfigs {
            pooling: Some(pooling),
            preprocessor: None,
            modules: None,
            model: Some(r#"{"hidden_size":1,"max_position_embeddings":32}"#),
            tokenizer: None,
            sentence_bert: None,
        },
        onnx_bytes: &onnx,
        tokenizer_bytes: TOKENIZER.as_bytes(),
    })
    .unwrap()
}

#[test]
fn hf_text_embed_uses_discovered_names_pooling_and_normalize() {
    let dir = std::env::temp_dir().join(format!("scm-hf-embed-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("onnx")).unwrap();
    fs::write(dir.join("onnx/model.onnx"), toy_onnx()).unwrap();
    fs::write(dir.join("tokenizer.json"), TOKENIZER).unwrap();
    let mean = spec(r#"{"pooling_mode_mean_tokens":true,"word_embedding_dimension":1}"#);
    let extra = mean.extra.as_ref().unwrap();
    assert_eq!(extra["onnx_input_ids"], "token_ids");
    assert_eq!(extra["onnx_attention_mask"], "attn_mask");
    assert_eq!(extra["onnx_output"], "token_states");
    assert!(extra.get("onnx_token_type_ids").is_none());
    let rows = load_encoder(&mean, &dir)
        .unwrap()
        .embed_batch(&["hello", "hello world"])
        .unwrap();
    assert_eq!((rows[[0, 0]], rows[[1, 0]]), (2.0, 4.0));

    let mut cls = mean.clone();
    cls.pooling = Pooling::Cls;
    assert_eq!(
        load_encoder(&cls, &dir)
            .unwrap()
            .embed_batch(&["hello world"])
            .unwrap()[[0, 0]],
        2.0
    );

    let mut normalized = mean.clone();
    normalized
        .extra
        .as_mut()
        .unwrap()
        .insert("normalize".into(), true.into());
    let rows = load_encoder(&normalized, &dir)
        .unwrap()
        .embed_batch(&["hello", "hello world"])
        .unwrap();
    assert_eq!((rows[[0, 0]], rows[[1, 0]]), (1.0, 1.0));

    let mut shipped = mean;
    shipped.extra = None;
    let err = load_encoder(&shipped, &dir)
        .unwrap()
        .embed_batch(&["hello"])
        .unwrap_err()
        .to_string();
    assert!(err.contains("unsupported ONNX input token_ids"), "{err}");
    let _ = fs::remove_dir_all(&dir);
}
