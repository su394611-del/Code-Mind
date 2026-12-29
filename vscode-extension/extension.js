// CodeMind for VS Code: offline fill-in-the-middle inline completions.
// The model runs in a local Python process (codemind_worker.py); code never leaves the machine.
"use strict";
const { spawn } = require("node:child_process");
const fs = require("node:fs");
const path = require("node:path");
const readline = require("node:readline");
const vscode = require("vscode");

const LANGUAGES = ["python", "java", "javascript", "javascriptreact", "typescript", "typescriptreact"];
const CONTEXT_CHARS = { prefix: 8000, suffix: 4000 };   // the worker trims to token budgets

function activate(context) {
    const log = vscode.window.createOutputChannel("CodeMind");
    const status = vscode.window.createStatusBarItem(vscode.StatusBarAlignment.Right, 100);
    status.command = "codemind.showMenu";
    context.subscriptions.push(log, status);

    let worker;          // child process
    let ready = false;
    let failed = false;
    let pending;         // { id, key, promise, resolve }
    let cached;          // { key, completion }
    let sequence = 0;

    const cfg = () => vscode.workspace.getConfiguration("codemind");

    function setStatus(icon, text, tooltip) {
        status.text = `$(${icon}) ${text}`;
        status.tooltip = tooltip || "CodeMind: click for options";
        status.show();
    }
    function idleStatus() {
        if (!cfg().get("enabled")) setStatus("circle-slash", "CodeMind", "CodeMind inline completions are off");
        else if (failed) setStatus("warning", "CodeMind", "CodeMind failed to start: see the CodeMind output");
        else if (worker && !ready) setStatus("sync~spin", "CodeMind loading", "Loading the model");
        else if (ready) setStatus("check", "CodeMind");
        else setStatus("sparkle", "CodeMind", "CodeMind starts on your first completion");
    }
    idleStatus();

    function settle(completion) {
        if (!pending) return;
        const request = pending;
        pending = undefined;
        if (completion !== undefined) cached = { key: request.key, completion };
        request.resolve(completion);
    }

    function fail(message) {
        failed = true;
        ready = false;
        log.appendLine(`[error] ${message}`);
        settle(undefined);
        idleStatus();
    }

    function stop() {
        if (worker) {
            const w = worker;
            worker = undefined;
            ready = false;
            w.kill();
        }
        settle(undefined);
    }

    function start() {
        if (worker || failed) return;
        const c = cfg();
        const python = c.get("pythonPath") || "python";
        const model = c.get("modelPath");
        const local = !!model && fs.existsSync(model) && fs.statSync(model).isDirectory();
        const args = ["-u", path.join(context.extensionPath, "codemind_worker.py"),
            "--model", model, "--device", c.get("device"), "--quantization", c.get("quantization"),
            "--prefix-tokens", String(c.get("prefixTokens")), "--suffix-tokens", String(c.get("suffixTokens"))];
        log.appendLine(`[start] ${python} ${args.slice(1).join(" ")}`);
        const env = { ...process.env, HF_HUB_DISABLE_PROGRESS_BARS: "1", PYTHONDONTWRITEBYTECODE: "1", PYTHONUTF8: "1" };
        if (local) { env.HF_HUB_OFFLINE = "1"; env.TRANSFORMERS_OFFLINE = "1"; }  // no network at all
        const child = spawn(python, args, { env, windowsHide: true });
        worker = child;
        ready = false;
        idleStatus();
        child.stderr.setEncoding("utf8").on("data", text => log.append(text));
        child.stdin.on("error", error => fail(error.message));
        child.on("error", error => fail(`Could not start Python (${python}): ${error.message}. Set codemind.pythonPath.`));
        child.on("exit", code => {
            if (worker !== child) return;           // stopped on purpose
            worker = undefined;
            ready = false;
            if (code !== 0 && code !== null) fail(`The CodeMind process stopped (exit code ${code}).`);
            settle(undefined);
            idleStatus();
        });
        readline.createInterface({ input: child.stdout }).on("line", line => {
            let message;
            try { message = JSON.parse(line); } catch { log.appendLine(line); return; }
            if (message.ready) {
                ready = true;
                log.appendLine(`[ready] ${message.model} on ${message.device} (${message.precision})`);
                idleStatus();
                const editor = vscode.window.activeTextEditor;   // offer a suggestion right away
                if (editor && LANGUAGES.includes(editor.document.languageId)) {
                    vscode.commands.executeCommand("editor.action.inlineSuggest.trigger");
                }
            } else if (message.fatal) {
                fail(message.fatal);
            } else if (pending && message.id === pending.id) {
                if (message.error) log.appendLine(`[request ${message.id}] ${message.error}`);
                else if (cfg().get("logTimings")) log.appendLine(`[request ${message.id}] ${message.ms} ms`);
                settle(message.error ? undefined : message.completion);
            }
        });
    }

    async function complete(document, position, token) {
        const version = document.version;
        const valid = () => !token.isCancellationRequested && document.version === version;
        const offset = document.offsetAt(position);
        const key = JSON.stringify([document.uri.toString(), version, offset]);
        await new Promise(resolve => setTimeout(resolve, cfg().get("debounceMs")));
        if (!valid()) return undefined;
        while (pending) {                            // one request at a time
            await pending.promise;
            if (!valid()) return undefined;
        }
        if (cached && cached.key === key) return cached.completion;
        start();
        if (!worker || failed || !ready) return undefined;   // still loading: no suggestion yet

        const prefix = document.getText(new vscode.Range(document.positionAt(Math.max(0, offset - CONTEXT_CHARS.prefix)), position));
        const suffix = document.getText(new vscode.Range(position, document.positionAt(offset + CONTEXT_CHARS.suffix)));
        if (!prefix.trim()) return undefined;
        let resolve;
        const promise = new Promise(r => { resolve = r; });
        const id = ++sequence;
        pending = { id, key, promise, resolve };
        setStatus("sync~spin", "CodeMind", "Generating");
        worker.stdin.write(JSON.stringify({
            id, prefix, suffix,
            max_new_tokens: cfg().get("maxNewTokens"),
            multiline: cfg().get("multiline"),
        }) + "\n");
        const completion = await promise;
        idleStatus();
        return valid() ? completion : undefined;
    }

    context.subscriptions.push(
        vscode.languages.registerInlineCompletionItemProvider(LANGUAGES, {
            async provideInlineCompletionItems(document, position, _ctx, token) {
                if (!cfg().get("enabled")) return [];
                const completion = await complete(document, position, token);
                return completion ? [new vscode.InlineCompletionItem(completion, new vscode.Range(position, position))] : [];
            },
        }),
        vscode.commands.registerCommand("codemind.suggest", async () => {
            const editor = vscode.window.activeTextEditor;
            if (!editor || !LANGUAGES.includes(editor.document.languageId)) {
                vscode.window.showInformationMessage("CodeMind works in Python, Java, JavaScript and TypeScript files.");
                return;
            }
            if (!cfg().get("enabled")) await cfg().update("enabled", true, vscode.ConfigurationTarget.Global);
            if (failed) { failed = false; stop(); }
            start();
            if (!ready) vscode.window.setStatusBarMessage("CodeMind is loading the model…", 4000);
            await vscode.commands.executeCommand("editor.action.inlineSuggest.trigger");
        }),
        vscode.commands.registerCommand("codemind.toggle", async () => {
            const on = !cfg().get("enabled");
            await cfg().update("enabled", on, vscode.ConfigurationTarget.Global);
            if (!on) stop();
            vscode.window.setStatusBarMessage(`CodeMind inline completions ${on ? "on" : "off"}`, 3000);
            idleStatus();
        }),
        vscode.commands.registerCommand("codemind.restart", () => {
            failed = false; cached = undefined; stop(); start();
        }),
        vscode.commands.registerCommand("codemind.showLog", () => log.show(true)),
        vscode.commands.registerCommand("codemind.showMenu", async () => {
            const pick = await vscode.window.showQuickPick([
                { label: cfg().get("enabled") ? "$(circle-slash) Turn inline completions off" : "$(check) Turn inline completions on", id: "codemind.toggle" },
                { label: "$(sparkle) Suggest at cursor", id: "codemind.suggest" },
                { label: "$(debug-restart) Restart the model", id: "codemind.restart" },
                { label: "$(output) Show log", id: "codemind.showLog" },
                { label: "$(gear) Settings", id: "settings" },
            ], { placeHolder: "CodeMind" });
            if (!pick) return;
            if (pick.id === "settings") await vscode.commands.executeCommand("workbench.action.openSettings", "codemind");
            else await vscode.commands.executeCommand(pick.id);
        }),
        vscode.workspace.onDidChangeConfiguration(event => {
            const restartKeys = ["pythonPath", "modelPath", "device", "quantization", "prefixTokens", "suffixTokens"];
            if (restartKeys.some(k => event.affectsConfiguration(`codemind.${k}`))) {
                failed = false; cached = undefined; stop();
                log.appendLine("[config] model settings changed; the model reloads on the next completion");
            }
            if (event.affectsConfiguration("codemind")) idleStatus();
        }),
        { dispose: stop },
    );
    // Load the model as soon as a supported file is open, so the first suggestion is not delayed.
    if (cfg().get("enabled") && cfg().get("preload")) start();
}

function deactivate() {}

module.exports = { activate, deactivate };
