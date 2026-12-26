{
  description = "Threes Rust development shell";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";

  outputs = { nixpkgs, ... }:
    let
      systems = [ "aarch64-darwin" "aarch64-linux" "x86_64-linux" ];
    in
    {
      devShells = nixpkgs.lib.genAttrs systems (system:
        let
          pkgs = nixpkgs.legacyPackages.${system};
          host = pkgs.stdenv.hostPlatform;
        in
        {
          default = pkgs.mkShell ({
            packages = with pkgs; [ rustc cargo rustfmt clippy rust-analyzer ];
            RUST_SRC_PATH = pkgs.rustPlatform.rustLibSrc;
          } // pkgs.lib.optionalAttrs host.isDarwin {
            # An empty value from VS Code's direnv extension breaks rustc.
            MACOSX_DEPLOYMENT_TARGET = host.darwinMinVersion;
          });
        });
    };
}
