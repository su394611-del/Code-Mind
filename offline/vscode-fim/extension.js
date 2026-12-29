const { spawn } = require("node:child_process");
const path = require("node:path");
const readline = require("node:readline");
const vscode = require("vscode");

const languages = ["python", "java", "javascript", "javascriptreact", "typescript", "typescriptreact"];

function activate(context) {
    const log = vscode.window.createOutputChannel("Qwen Local FIM");
    const status = vscode.window.createStatusBarItem(vscode.StatusBarAlignment.Right);
    status.command = "qwenLocalFim.suggest";
    status.tooltip = "Qwen FIM: Suggest at Cursor";
    context.subscriptions.push(log, status);
    let worker;
    let pending;
    let cached;
    let sequence = 0;
    let failed = false;

    function updateStatus(text) {
        status.text = text;
        status.show();
    }
    updateStatus("$(code) Qwen FIM");

    function settle(completion) {
        if (!pending) return;
        const request = pending;
        pending = undefined;
        if (completion !== undefined) cached = { key: request.key, completion };
        request.resolve(completion);
    }

    function fail(message) {
        failed = true;
        log.appendLine(message);
        updateStatus("$(warning) Qwen FIM");
        settle(undefined);
    }

    function start() {
        if (worker || failed) return;
        updateStatus("$(sync~spin) Qwen FIM loading");
        const python = vscode.workspace.getConfiguration("qwenLocalFim").get("pythonPath", "python");
        const process = spawn(python, ["-u", path.join(context.extensionPath, "fim_worker.py")], {
            env: {
                ...globalThis.process.env,
                HF_HUB_OFFLINE: "1",
                TRANSFORMERS_OFFLINE: "1",
                HF_HUB_DISABLE_PROGRESS_BARS: "1",
                PYTHONDONTWRITEBYTECODE: "1",
                PYTHONUTF8: "1",
            },
            windowsHide: true,
        });
        worker = process;
        process.stderr.setEncoding("utf8").on("data", text => log.append(text));
        process.stdin.on("error", error => fail(error.message));
        process.on("error", error => fail(error.message));
        process.on("exit", code => {
            worker = undefined;
            if (code !== 0) fail(`Qwen inference process stopped (${code}).`);
            settle(undefined);
        });
        const output = readline.createInterface({ input: process.stdout });
        output.on("line", line => {
            let message;
            try {
                message = JSON.parse(line);
            } catch {
                log.appendLine(line);
                return;
            }
            if (message.ready) {
                updateStatus(pending ? "$(sync~spin) Qwen FIM" : "$(check) Qwen FIM");
            } else if (message.fatal) {
                fail(message.fatal);
            } else if (pending && message.id === pending.id) {
                if (message.error) log.appendLine(message.error);
                settle(message.completion);
                updateStatus(message.error ? "$(warning) Qwen FIM" : "$(check) Qwen FIM");
            }
        });
    }

    async function complete(document, position, token) {
        const version = document.version;
        const valid = () => !token.isCancellationRequested && document.version === version;
        const offset = document.offsetAt(position);
        const key = JSON.stringify([document.uri.toString(), version, offset]);
        await new Promise(resolve => setTimeout(resolve, 175));
        if (!valid()) return;
        while (pending) {
            await pending.promise;
            if (!valid()) return;
        }
        if (cached?.key === key) return cached.completion;
        start();
        if (!worker || failed) return;

        const prefix = document.getText(new vscode.Range(document.positionAt(Math.max(0, offset - 4800)), position));
        const suffix = document.getText(new vscode.Range(position, document.positionAt(offset + 2400)));
        if (!prefix.trim()) return;
        let resolve;
        const promise = new Promise(resolver => { resolve = resolver; });
        const id = ++sequence;
        pending = { id, key, promise, resolve };
        worker.stdin.write(JSON.stringify({ id, prefix, suffix }) + "\n");
        const completion = await promise;
        return valid() ? completion : undefined;
    }

    context.subscriptions.push(
        vscode.languages.registerInlineCompletionItemProvider(languages, {
            async provideInlineCompletionItems(document, position, _context, token) {
                const completion = await complete(document, position, token);
                return completion
                    ? [new vscode.InlineCompletionItem(completion, new vscode.Range(position, position))]
                    : [];
            },
        }),
        vscode.commands.registerCommand("qwenLocalFim.suggest", async () => {
            const editor = vscode.window.activeTextEditor;
            if (!editor || !languages.includes(editor.document.languageId)) {
                vscode.window.showInformationMessage("Open a Python, Java, JavaScript, or TypeScript file to use Qwen FIM.");
                return;
            }
            if (failed) {
                if (worker) worker.kill();
                else failed = false;
            }
            await vscode.commands.executeCommand("editor.action.inlineSuggest.trigger");
        }),
        { dispose: () => { if (worker) worker.kill(); } },
    );
}

module.exports = { activate };
