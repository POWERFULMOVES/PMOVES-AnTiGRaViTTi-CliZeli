const path = require("path")
const fs = require("fs")

// Mesh-portable Pinokio Plugin Launcher for Antigravity PMOVES
// Supports both cloud Antigravity CLI (`agy`) and local Ollama/vLLM/TensorZero
// execution via `agy-local` (google-antigravity SDK LocalOpenAIAgentConfig).
// Deploy into: PINOKIO_HOME/plugin/antigravity-pmoves
const isWin = process.platform === "win32"

function localBin() {
  return path.join(
    __dirname,
    "venv",
    isWin ? "Scripts" : "bin",
    isWin ? "agy-local.exe" : "agy-local"
  )
}

function resolveRunner(kernel) {
  const bin = localBin()
  if (fs.existsSync(bin)) {
    return bin
  }
  if (kernel && typeof kernel.which === "function" && kernel.which("agy")) {
    return "agy"
  }
  return bin
}

module.exports = {
  path: "plugin",
  title: "Antigravity PMOVES",
  link: "https://github.com/POWERFULMOVES/PMOVES-AnTiGRaViTTi-CliZeli",
  description:
    "Mesh-portable Antigravity CLI & local Ollama/vLLM/TensorZero runner (PMOVES fork). Supports interactive sessions and unattended one-off jobs.",
  installed: (kernel, info) => {
    return fs.existsSync(localBin()) || Boolean(kernel.which("agy"))
  },
  install: [
    {
      method: "shell.run",
      params: {
        venv: "venv",
        path: __dirname,
        message: [
          "pip install --upgrade pip",
          "pip install -e \"../..[sdk]\"",
        ],
      },
    },
  ],
  update: [
    {
      method: "shell.run",
      params: {
        path: path.resolve(__dirname, "..", ".."),
        message: "git pull",
      },
    },
    {
      method: "shell.run",
      params: {
        venv: "venv",
        path: __dirname,
        message: "pip install -e \"../..[sdk]\"",
      },
    },
  ],
  uninstall: [
    {
      method: "fs.rm",
      params: {
        path: path.join(__dirname, "venv"),
      },
    },
  ],
  run: (kernel) => {
    const runner = resolveRunner(kernel)
    const useLocal = runner === localBin()
    return [
      {
        id: "run",
        method: "shell.run",
        params: {
          message: useLocal
            ? {
                _: [runner],
                print: "{{args.prompt || undefined}}",
              }
            : {
                _: [runner, "{{args.prompt || undefined}}"],
              },
          path: "{{args.cwd}}",
          buffer: 1024,
          input: true,
        },
      },
    ]
  },
  job: (kernel) => {
    const runner = resolveRunner(kernel)
    return [
      {
        method: "shell.run",
        params: {
          message: {
            _: [runner, "-p", "{{args.prompt}}"],
          },
          path: "{{args.cwd}}",
        },
      },
    ]
  },
}
