{
  description = "aoewif Haskell development environment";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    haskellNix = {
      url = "github:ican-group/haskell.nix";
      inputs.hackage.follows = "hackage";
    };
    # Update the solver's snapshot independently with `nix flake update hackage`.
    hackage = {
      url = "github:ican-group/hackage.nix";
      flake = false;
    };
    # Keep GHC and its ABI-sensitive tools together. haskell.nix skips HLS on
    # 9.14.2; https://hydra.nixos.org/eval/1832844 has matching x86_64-linux binaries.
    haskell-nixpkgs.url = "github:NixOS/nixpkgs/07ad30fcd033f224d5ff32cd72f60a36e5a49241";
    git-hooks = {
      url = "github:cachix/git-hooks.nix";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs =
    {
      git-hooks,
      haskellNix,
      haskell-nixpkgs,
      nixpkgs,
      ...
    }:
    let
      systems = [
        "aarch64-darwin"
        "aarch64-linux"
        "x86_64-linux"
      ];
      forAllSystems = nixpkgs.lib.genAttrs systems;
      mkCudaPackages =
        system:
        let
          pkgs = import nixpkgs {
            inherit system;
            config.allowUnfreePredicate =
              package:
              builtins.elem (nixpkgs.lib.getName package) [
                "cuda_nvcc"
                "cuda_cudart"
                "cuda_crt"
                "libnvvm"
              ];
          };
          # CUDA 13.0's bundled CCCL does not enable tcgen05 wrappers for sm_103a.
          cccl = pkgs.stdenvNoCC.mkDerivation rec {
            pname = "cccl";
            version = "3.4.2";
            src = pkgs.fetchFromGitHub {
              owner = "NVIDIA";
              repo = "cccl";
              tag = "v${version}";
              hash = "sha256-HA7J5ZzMwiJ4xqKtbWzPBVm06FhP/EmL/AAgUEYkucc=";
            };
            dontConfigure = true;
            dontBuild = true;
            installPhase = ''
              runHook preInstall
              mkdir -p "$out/include"
              cp -r libcudacxx/include/. "$out/include/"
              cp -r cub/cub thrust/thrust "$out/include/"
              runHook postInstall
            '';
          };
        in
        # flake.lock pins nvcc 13.0.88 and its host compiler as well.
        pkgs.cudaPackages_13_0.overrideScope (_: _: { inherit cccl; });
      compiler = "ghc9142";
      haskellPkgs = forAllSystems (
        system:
        import haskell-nixpkgs {
          inherit system;
          config = haskellNix.config // {
            # The local package declares license: NONE in package.yaml.
            allowUnfreePredicate =
              package:
              builtins.elem (nixpkgs.lib.getName package) [
                "aoewif-lib-aoewif"
                "aoewif-test-aoewif-test"
              ];
          };
          overlays = [ haskellNix.overlay ];
        }
      );
      projects = forAllSystems (
        system:
        haskellPkgs.${system}.haskell-nix.cabalProject' {
          src = ./.;
          compiler-nix-name = compiler;
          compilerSelection = pkgs: pkgs.haskell.compiler;
          supportHpack = true;
          hpack = nixpkgs.legacyPackages.${system}.haskellPackages.hpack;
          shell.withHoogle = false;
        }
      );
      # Cabal needs a source repository for build-tool-depends even when the
      # executable is on PATH. Use the exact tarball from the project's plan.
      mkCabalConfig =
        pkgs: project:
        let
          discover = project.hsPkgs.hspec-discover;
          hspecDiscoverRepository = pkgs.linkFarm "hspec-discover-cabal-repository" [
            {
              name = "hspec-discover-${discover.identifier.version}.tar.gz";
              path = discover.src;
            }
          ];
        in
        pkgs.writeText "aoewif-cabal.config" ''
          repository hspec-discover
            url: file+noindex://${hspecDiscoverRepository}#shared-cache
          active-repositories: hspec-discover
        '';
      mkPreCommitCheck =
        system:
        let
          pkgs = nixpkgs.legacyPackages.${system};
          project = projects.${system};
          ghc = project.shell.ghc;
          cabalConfig = mkCabalConfig pkgs project;
          haskellFormat = pkgs.writeShellApplication {
            name = "fourmolu-then-stylish-haskell";
            runtimeInputs = [
              pkgs.fourmolu
              pkgs.stylish-haskell
            ];
            text = ''
              fourmolu --mode inplace "$@"
              stylish-haskell --inplace "$@"
            '';
          };
          testCheck = pkgs.writeShellApplication {
            name = "test-check";
            runtimeInputs = [
              ghc
              pkgs.cabal-install
              pkgs.haskellPackages.hpack
            ];
            text = ''
              export CABAL_CONFIG=${cabalConfig}
              hpack
              cabal_cache="$PWD/dist-newstyle/pre-commit-cabal-cache"
              cabal_store="$PWD/dist-newstyle/pre-commit-cabal-store-$(ghc --numeric-version)"
              cabal \
                --remote-repo-cache="$cabal_cache" \
                --store-dir="$cabal_store" \
                test
            '';
          };
          weederCheck = pkgs.writeShellApplication {
            name = "weeder-check";
            runtimeInputs = [
              ghc
              pkgs.cabal-install
              pkgs.haskellPackages.hpack
              haskellPkgs.${system}.haskell.packages.${compiler}.weeder
            ];
            text = ''
              export CABAL_CONFIG=${cabalConfig}
              hpack
              cabal_cache="$PWD/dist-newstyle/pre-commit-cabal-cache"
              cabal_store="$PWD/dist-newstyle/pre-commit-cabal-store-$(ghc --numeric-version)"
              weeder_build_dir="dist-newstyle/weeder-$(ghc --numeric-version)"
              cabal \
                --remote-repo-cache="$cabal_cache" \
                --store-dir="$cabal_store" \
                build all \
                --enable-tests \
                --builddir="$weeder_build_dir" \
                --ghc-options=-fwrite-ide-info
              weeder \
                --config weeder.toml \
                --hie-directory "$weeder_build_dir" \
                --require-hs-files
            '';
          };
        in
        git-hooks.lib.${system}.run {
          src = ./.;
          hooks = {
            fourmolu-then-stylish-haskell = {
              enable = true;
              name = "fourmolu then stylish-haskell";
              package = haskellFormat;
              entry = "${haskellFormat}/bin/fourmolu-then-stylish-haskell";
              files = "\\.l?hs(-boot)?$";
              before = [
                "hlint"
                "test"
                "weeder"
              ];
            };
            hlint = {
              enable = true;
              name = "hlint";
              description = "Lint Haskell sources.";
              package = pkgs.hlint;
              entry = "${pkgs.hlint}/bin/hlint";
              files = "\\.l?hs(-boot)?$";
              before = [
                "test"
                "weeder"
              ];
            };
            test = {
              enable = true;
              name = "test";
              description = "Run the test suite.";
              package = testCheck;
              entry = "${testCheck}/bin/test-check";
              files = "(\\.l?hs(-boot)?$|(^|/)package\\.yaml$)";
              pass_filenames = false;
              before = [ "weeder" ];
            };
            weeder = {
              enable = true;
              name = "weeder";
              description = "Whole-program dead-code analysis.";
              package = weederCheck;
              entry = "${weederCheck}/bin/weeder-check";
              files = "(\\.l?hs(-boot)?$|(^|/)package\\.yaml$|^weeder\\.toml$)";
              pass_filenames = false;
            };
          };
        };
    in
    {
      packages = forAllSystems (system: {
        default = projects.${system}.hsPkgs.aoewif.components.library;
      });

      checks = forAllSystems (system: {
        aoewif-test = projects.${system}.hsPkgs.aoewif.checks.aoewif-test;
        pre-commit-check = mkPreCommitCheck system;
      });

      devShells = forAllSystems (
        system:
        let
          pkgs = nixpkgs.legacyPackages.${system};
          project = projects.${system};
          tools = haskellPkgs.${system}.haskell.packages.${compiler};
          hls = pkgs.writeShellScriptBin "hls" ''
            exec ${tools.haskell-language-server}/bin/haskell-language-server-wrapper "$@"
          '';
          preCommitCheck = mkPreCommitCheck system;
          haskellShell = project.shell.overrideAttrs (old: {
            CABAL_CONFIG = mkCabalConfig pkgs project;
            nativeBuildInputs =
              old.nativeBuildInputs
              ++ [
                pkgs.cabal-install
                pkgs.haskellPackages.fast-tags
                pkgs.fourmolu
                pkgs.haskellPackages.hpack
                tools.haskell-language-server
                tools.weeder
                pkgs.stylish-haskell
                hls
              ]
              ++ preCommitCheck.enabledPackages;
            shellHook = (old.shellHook or "") + "\n" + preCommitCheck.shellHook;
          });
          cudaPackages = mkCudaPackages system;
          cudaShell = haskellShell.overrideAttrs (old: {
            nativeBuildInputs = old.nativeBuildInputs ++ [ cudaPackages.cuda_nvcc ];
            # Prefer the pinned CCCL and provide headers/libraries to plain nvcc calls.
            NVCC_PREPEND_FLAGS = builtins.concatStringsSep " " [
              "-I${cudaPackages.cccl}/include"
              "-I${cudaPackages.cuda_cudart}/include"
              "-I${cudaPackages.cuda_crt}/include"
              "-L${cudaPackages.cuda_cudart}/lib"
            ];
          });
        in
        {
          # Existing `use flake` selects CUDA on Linux without requiring a GPU.
          default = if pkgs.stdenv.hostPlatform.isLinux then cudaShell else haskellShell;
          haskell = haskellShell;
        }
        // pkgs.lib.optionalAttrs pkgs.stdenv.hostPlatform.isLinux { cuda = cudaShell; }
      );

      formatter = forAllSystems (system: nixpkgs.legacyPackages.${system}.nixfmt);
    };
}
