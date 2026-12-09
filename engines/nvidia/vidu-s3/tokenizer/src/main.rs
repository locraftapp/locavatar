use std::error::Error;
use std::io::{self, Read};
use tokenizers::{Tokenizer, TruncationParams};

fn main() -> Result<(), Box<dyn Error + Send + Sync>> {
    let path = std::env::args_os().nth(1).ok_or("Expected tokenizer.json")?;
    let mut tokenizer = Tokenizer::from_file(path)?;
    tokenizer.with_truncation(Some(TruncationParams {
        max_length: 4096,
        ..TruncationParams::default()
    }))?;
    let mut input = String::new();
    io::stdin().read_to_string(&mut input)?;
    let captions: Vec<String> = serde_json::from_str(&input)?;
    let encoded = tokenizer.encode_batch(captions, true)?;
    let ids: Vec<_> = encoded.iter().map(|sequence| sequence.get_ids()).collect();
    serde_json::to_writer(io::stdout(), &ids)?;
    Ok(())
}
