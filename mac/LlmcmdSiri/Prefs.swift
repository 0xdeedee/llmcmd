import Foundation

/// A folder llmcmd works in, with the name you say to Siri ("ask llmcmd about yoyo").
struct Project: Codable, Hashable, Identifiable, Sendable {
    var id: String = UUID().uuidString
    var name: String
    var path: String
}

/// The app's settings, kept in UserDefaults. Plain static accessors, so the Siri intents can read
/// them from any thread; the settings window edits the same keys.
enum Prefs {
    static let defaults = UserDefaults.standard

    enum Key {
        static let projects = "projects"
        static let defaultProject = "defaultProject"
        static let llmcmdPath = "llmcmdPath"
        static let voiceActions = "voiceActions"
        static let extraArgs = "extraArgs"
        static let waitSeconds = "waitSeconds"
    }

    static var projects: [Project] {
        get {
            guard let data = defaults.data(forKey: Key.projects),
                  let list = try? JSONDecoder().decode([Project].self, from: data) else { return [] }
            return list
        }
        set {
            if let data = try? JSONEncoder().encode(newValue) {
                defaults.set(data, forKey: Key.projects)
            }
        }
    }

    static var defaultProjectID: String? {
        get { defaults.string(forKey: Key.defaultProject) }
        set { defaults.set(newValue, forKey: Key.defaultProject) }
    }

    /// The project used when Siri isn't told one: the default, else the only one.
    static var defaultProject: Project? {
        let list = projects
        if let id = defaultProjectID, let p = list.first(where: { $0.id == id }) {
            return p
        }
        return list.count == 1 ? list.first : nil
    }

    static var llmcmdPath: String {
        get {
            if let p = defaults.string(forKey: Key.llmcmdPath), !p.isEmpty { return p }
            return findLlmcmd() ?? ""
        }
        set { defaults.set(newValue, forKey: Key.llmcmdPath) }
    }

    /// none: read only · saved: what you approved in llmcmd before · all: everything
    static var voiceActions: String {
        get { defaults.string(forKey: Key.voiceActions) ?? "none" }
        set { defaults.set(newValue, forKey: Key.voiceActions) }
    }

    /// e.g. "--server gpu" or "--backend vllm --host http://fai-node1:8000"
    static var extraArgs: String {
        get { defaults.string(forKey: Key.extraArgs) ?? "" }
        set { defaults.set(newValue, forKey: Key.extraArgs) }
    }

    /// How long Siri waits for an answer before saying it will send a notification instead.
    static var waitSeconds: Double {
        get {
            let v = defaults.double(forKey: Key.waitSeconds)
            return v > 0 ? v : 25
        }
        set { defaults.set(newValue, forKey: Key.waitSeconds) }
    }

    /// Where `pip install` and `pipx` usually put the llmcmd command.
    static func findLlmcmd() -> String? {
        let home = NSHomeDirectory()
        let candidates = [
            "\(home)/.local/bin/llmcmd",
            "/opt/homebrew/bin/llmcmd",
            "/usr/local/bin/llmcmd",
            "\(home)/devel/llmcmd/.venv/bin/llmcmd",
        ]
        return candidates.first { FileManager.default.isExecutableFile(atPath: $0) }
    }

    /// Splits "--server gpu --ctx 64k" into arguments; quotes keep spaces together.
    static func splitArgs(_ text: String) -> [String] {
        var out: [String] = []
        var current = ""
        var quote: Character? = nil
        var inWord = false
        for ch in text {
            if let q = quote {
                if ch == q { quote = nil } else { current.append(ch) }
            } else if ch == "\"" || ch == "'" {
                quote = ch
                inWord = true
            } else if ch == " " || ch == "\t" || ch == "\n" {
                if inWord { out.append(current); current = ""; inWord = false }
            } else {
                current.append(ch)
                inWord = true
            }
        }
        if inWord { out.append(current) }
        return out
    }
}
