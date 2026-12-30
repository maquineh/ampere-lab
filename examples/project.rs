//! Run against a server with a compatible text collection.
use ampere_lab::{client::Client, LabResult};
use std::env;
#[tokio::main]
async fn main() -> LabResult<()> {
    let c = Client::new(
        &env::var("AMPERE_URL")?,
        &env::var("TENANT")?,
        env::var("PROJECT")?.parse()?,
        &env::var("ACCESS_TOKEN")?,
    )?;
    println!("{}", c.search("timeout", 5).await?);
    Ok(())
}
