fn main() {
    std::env::set_var("PROTOC", protoc_bin_vendored::protoc_bin_path().unwrap());
    tonic_build::configure()
        .compile_protos(
            &["db/vector.proto"],
            &[
                std::path::PathBuf::from("db"),
                protoc_bin_vendored::include_path().unwrap(),
            ],
        )
        .unwrap();
}
