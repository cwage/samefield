{
  description = "Development shell for SameField";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-26.11";

  outputs =
    { nixpkgs, ... }:
    let
      systems = [
        "x86_64-linux"
        "aarch64-linux"
      ];
      forEachSystem = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});
    in
    {
      devShells = forEachSystem (
        pkgs:
        let
          python = pkgs.python312;
          # uv installs the prebuilt wheels pinned in uv.lock. Besides glibc
          # they load libstdc++, libgcc_s and libz, which NixOS keeps out of
          # the default search path.
          wheelLibraries = pkgs.lib.makeLibraryPath [
            pkgs.stdenv.cc.cc.lib
            pkgs.zlib
          ];
          # Only uv and the commands it starts see these libraries. Exporting
          # the path for the whole shell can break host programs on other
          # distributions.
          uv = pkgs.writeShellScriptBin "uv" ''
            export LD_LIBRARY_PATH="${wheelLibraries}''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
            exec ${pkgs.uv}/bin/uv "$@"
          '';
        in
        {
          default = pkgs.mkShell {
            packages = [
              python
              uv
            ];
            # Use the interpreter from this shell. A Python that uv downloads
            # cannot start on NixOS.
            UV_PYTHON = python.interpreter;
            UV_PYTHON_DOWNLOADS = "never";
          };
        }
      );
    };
}
