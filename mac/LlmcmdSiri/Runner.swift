import Foundation
import UserNotifications

/// What `llmcmd --voice --json` (or `--plan-status --json`) prints.
struct VoiceResult: Decodable, Sendable {
    var ok: Bool
    var error: String?
    var answer: String?
    var spoken: String?
    var plan: PlanInfo?
    var changed_files: [String]?

    struct PlanInfo: Decodable, Sendable {
        var request: String?
        var done: Int?
        var total: Int?
        var finished: Bool?
        var status: String?
        var current: String?
    }

    static func failure(_ message: String) -> VoiceResult {
        VoiceResult(ok: false, error: message, answer: nil, spoken: message, plan: nil, changed_files: nil)
    }

    /// What Siri says.
    var speech: String {
        if let s = spoken, !s.isEmpty { return s }
        if let a = answer, !a.isEmpty { return a }
        return error ?? "llmcmd gave no answer."
    }
}

/// Runs the llmcmd command line program. Every run is a separate process; Stop interrupts them all.
final class Runner: @unchecked Sendable {
    static let shared = Runner()

    private let lock = NSLock()
    private var running: [Process] = []

    var count: Int {
        lock.lock(); defer { lock.unlock() }
        return running.count
    }

    // ------------------------------------------------------------------ what the intents use
    func ask(_ question: String, in project: Project, newConversation: Bool) async -> VoiceResult {
        var args = ["--voice", "--json", "-r", project.path]
        if newConversation { args.append("--new") }
        return await run(args, tail: ["--", question], in: project)
    }

    func continuePlan(in project: Project) async -> VoiceResult {
        await run(["--voice", "--json", "--resume", "-r", project.path], tail: [], in: project)
    }

    func planStatus(in project: Project) async -> VoiceResult {
        // only reads the plan file: quick, and needs no model
        await run(["--plan-status", "--json", "-r", project.path], tail: [], in: project, extra: false)
    }

    /// Like Ctrl-C in a terminal: llmcmd stops, saves the plan, and answers "Stopped."
    func stopAll() -> Int {
        lock.lock()
        let list = running
        lock.unlock()
        for p in list where p.isRunning {
            p.interrupt()
        }
        return list.count
    }

    func forgetConversation(in project: Project) {
        let file = URL(fileURLWithPath: project.path).appendingPathComponent(".llmcmd/voice-session.json")
        try? FileManager.default.removeItem(at: file)
    }

    // ------------------------------------------------------------------ the process
    private func run(_ args: [String], tail: [String], in project: Project, extra: Bool = true) async -> VoiceResult {
        let exe = Prefs.llmcmdPath
        guard !exe.isEmpty, FileManager.default.isExecutableFile(atPath: exe) else {
            return .failure("I can't find the llmcmd program. Set its path in the llmcmd menu bar settings.")
        }
        guard FileManager.default.fileExists(atPath: project.path) else {
            return .failure("The folder of the project \(project.name) doesn't exist any more.")
        }
        let p = Process()
        p.executableURL = URL(fileURLWithPath: exe)
        p.arguments = args + (extra ? Prefs.splitArgs(Prefs.extraArgs) : []) + tail
        p.currentDirectoryURL = URL(fileURLWithPath: project.path)
        p.environment = Runner.environment()
        p.standardInput = FileHandle.nullDevice
        let out = Pipe()
        p.standardOutput = out
        p.standardError = Runner.logFile()

        lock.lock(); running.append(p); lock.unlock()
        defer {
            lock.lock(); running.removeAll { $0 === p }; lock.unlock()
        }

        let data: Data? = await withCheckedContinuation { (cont: CheckedContinuation<Data?, Never>) in
            DispatchQueue.global(qos: .userInitiated).async {
                do {
                    try p.run()
                } catch {
                    cont.resume(returning: nil)
                    return
                }
                let d = out.fileHandleForReading.readDataToEndOfFile()
                p.waitUntilExit()
                cont.resume(returning: d)
            }
        }
        guard let data else {
            return .failure("llmcmd couldn't be started. Check its path in the llmcmd menu bar settings.")
        }
        let text = String(decoding: data, as: UTF8.self)
        // the JSON object is the last line; anything before it would be stray output
        for line in text.split(separator: "\n").reversed() {
            if let d = line.data(using: .utf8), let r = try? JSONDecoder().decode(VoiceResult.self, from: d) {
                return r
            }
        }
        let tailText = text.trimmingCharacters(in: .whitespacesAndNewlines)
        return .failure(tailText.isEmpty ? "llmcmd stopped without an answer. Its log is in Library, Logs, llmcmd-siri."
                                         : String(tailText.suffix(300)))
    }

    /// Apps started by macOS get a bare PATH; llmcmd needs to find ollama, git, vllm …
    static func environment() -> [String: String] {
        var env = ProcessInfo.processInfo.environment
        let home = NSHomeDirectory()
        let extra = ["\(home)/.local/bin", "/opt/homebrew/bin", "/usr/local/bin"]
        env["PATH"] = (extra + [env["PATH"] ?? "/usr/bin:/bin:/usr/sbin:/sbin"]).joined(separator: ":")
        env["NO_COLOR"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        env["LLMCMD_VOICE_ACTIONS"] = Prefs.voiceActions
        return env
    }

    /// ~/Library/Logs/llmcmd-siri.log gets llmcmd's other output (server start, warnings).
    static func logFile() -> FileHandle {
        let url = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Logs/llmcmd-siri.log")
        if !FileManager.default.fileExists(atPath: url.path) {
            FileManager.default.createFile(atPath: url.path, contents: nil)
        }
        guard let h = try? FileHandle(forWritingTo: url) else { return FileHandle.nullDevice }
        h.seekToEndOfFile()
        let stamp = ISO8601DateFormatter().string(from: Date())
        h.write("\n==== \(stamp)\n".data(using: .utf8)!)
        return h
    }
}

/// Lets only the first of two racing tasks resume a continuation.
private final class Once: @unchecked Sendable {
    private let lock = NSLock()
    private var done = false

    func claim() -> Bool {
        lock.lock(); defer { lock.unlock() }
        if done { return false }
        done = true
        return true
    }
}

/// Waits for `task` at most `seconds`. nil: it is still running (and keeps running).
func waitUpTo<T: Sendable>(_ seconds: Double, for task: Task<T, Never>) async -> T? {
    let once = Once()
    return await withCheckedContinuation { (cont: CheckedContinuation<T?, Never>) in
        Task {
            let value = await task.value
            if once.claim() { cont.resume(returning: value) }
        }
        Task {
            try? await Task.sleep(nanoseconds: UInt64(seconds * 1_000_000_000))
            if once.claim() { cont.resume(returning: nil) }
        }
    }
}

enum Notifier {
    static func requestPermission() {
        UNUserNotificationCenter.current().requestAuthorization(options: [.alert, .sound]) { _, _ in }
    }

    static func post(_ title: String, _ body: String) {
        let content = UNMutableNotificationContent()
        content.title = title
        content.body = body
        content.sound = .default
        let request = UNNotificationRequest(identifier: UUID().uuidString, content: content, trigger: nil)
        UNUserNotificationCenter.current().add(request) { _ in }
    }
}
