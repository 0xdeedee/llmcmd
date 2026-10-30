import AppIntents
import AppKit
import SwiftUI

/// llmcmd for Siri: a small menu bar app. It gives Siri the llmcmd actions (see Intents.swift) and
/// runs the llmcmd command line program for them. The menu holds the settings and the last answer.
@main
struct LlmcmdSiriApp: App {
    init() {
        Notifier.requestPermission()
        LlmcmdShortcuts.updateAppShortcutParameters()
    }

    var body: some Scene {
        MenuBarExtra("llmcmd", systemImage: "waveform.and.mic") {
            SettingsView()
                .environmentObject(AppState.shared)
        }
        .menuBarExtraStyle(.window)
    }
}

/// What the menu shows: the last request and its answer, and the project list.
@MainActor
final class AppState: ObservableObject {
    static let shared = AppState()

    @Published var projects: [Project] = Prefs.projects
    @Published var defaultProjectID: String? = Prefs.defaultProject?.id
    @Published var lastRequest = ""
    @Published var lastAnswer = ""
    @Published var lastProject = ""
    @Published var lastChanged: [String] = []

    func record(what: String, project: String, result: VoiceResult) {
        lastRequest = what
        lastProject = project
        lastAnswer = result.answer?.isEmpty == false ? result.answer! : result.speech
        lastChanged = result.changed_files ?? []
    }

    func save() {
        Prefs.projects = projects
        if let id = defaultProjectID, !projects.contains(where: { $0.id == id }) {
            defaultProjectID = projects.first?.id
        }
        Prefs.defaultProjectID = defaultProjectID
        LlmcmdShortcuts.updateAppShortcutParameters()   // Siri learns the project names
    }

    func addProject() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.allowsMultipleSelection = false
        panel.prompt = "Add project"
        NSApp.activate(ignoringOtherApps: true)
        guard panel.runModal() == .OK, let url = panel.url else { return }
        projects.append(Project(name: url.lastPathComponent, path: url.path))
        if defaultProjectID == nil { defaultProjectID = projects.last?.id }
        save()
    }
}

struct SettingsView: View {
    @EnvironmentObject var state: AppState
    @AppStorage(Prefs.Key.llmcmdPath) private var llmcmdPath = Prefs.findLlmcmd() ?? ""
    @AppStorage(Prefs.Key.voiceActions) private var voiceActions = "none"
    @AppStorage(Prefs.Key.extraArgs) private var extraArgs = ""
    @AppStorage(Prefs.Key.waitSeconds) private var waitSeconds = 25.0
    @State private var testing = false

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text("llmcmd for Siri").font(.headline)
                Spacer()
                if Runner.shared.count > 0 || testing {
                    ProgressView().controlSize(.small)
                }
            }
            Text("Say “Ask llmcmd”, “llmcmd plan status”, “Continue the plan in llmcmd” or “Stop llmcmd”.")
                .font(.caption).foregroundStyle(.secondary)

            if !state.lastAnswer.isEmpty {
                GroupBox {
                    VStack(alignment: .leading, spacing: 4) {
                        Text("\(state.lastProject): \(state.lastRequest)")
                            .font(.caption).foregroundStyle(.secondary).lineLimit(2)
                        ScrollView {
                            Text(state.lastAnswer).textSelection(.enabled)
                                .frame(maxWidth: .infinity, alignment: .leading)
                        }
                        .frame(maxHeight: 160)
                        if !state.lastChanged.isEmpty {
                            Text("Changed: " + state.lastChanged.joined(separator: ", "))
                                .font(.caption).foregroundStyle(.secondary)
                        }
                    }
                }
            }

            Divider()
            Text("Projects").font(.subheadline.bold())
            if state.projects.isEmpty {
                Text("Add the folders you want to ask about. Siri uses the name you give each one.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            ForEach($state.projects) { $p in
                HStack {
                    Button {
                        state.defaultProjectID = p.id
                        state.save()
                    } label: {
                        Image(systemName: state.defaultProjectID == p.id ? "star.fill" : "star")
                    }
                    .buttonStyle(.borderless)
                    .help("Default project: used when you don't name one")
                    TextField("Name", text: $p.name, onCommit: { state.save() })
                        .frame(width: 110)
                    Text(p.path).font(.caption).foregroundStyle(.secondary)
                        .lineLimit(1).truncationMode(.head)
                    Spacer()
                    Button {
                        state.projects.removeAll { $0.id == p.id }
                        state.save()
                    } label: { Image(systemName: "minus.circle") }
                    .buttonStyle(.borderless)
                }
            }
            Button("Add project folder…") { state.addProject() }

            Divider()
            Text("llmcmd").font(.subheadline.bold())
            HStack {
                TextField("Path to the llmcmd command", text: $llmcmdPath)
                Button("Find") { llmcmdPath = Prefs.findLlmcmd() ?? llmcmdPath }
            }
            if !FileManager.default.isExecutableFile(atPath: llmcmdPath) {
                Text("Not found. Install llmcmd (pip install -e . in its folder) or enter its path.")
                    .font(.caption).foregroundStyle(.red)
            }
            Picker("By voice, llmcmd may", selection: $voiceActions) {
                Text("only read and search").tag("none")
                Text("do what I approved before").tag("saved")
                Text("do anything").tag("all")
            }
            TextField("Extra options, e.g. --server gpu", text: $extraArgs)
            Stepper("Siri waits \(Int(waitSeconds)) s, then notifies", value: $waitSeconds, in: 5...120, step: 5)

            Divider()
            HStack {
                Button("Test") { test() }.disabled(testing || Prefs.defaultProject == nil)
                    .help("Ask the default project “What is this project?”")
                Button("Stop") { _ = Runner.shared.stopAll() }
                Spacer()
                Button("Quit") { NSApp.terminate(nil) }
            }
        }
        .padding(14)
        .frame(width: 440)
    }

    private func test() {
        guard let p = Prefs.defaultProject else { return }
        testing = true
        Task {
            let r = await Runner.shared.ask("What is this project? One sentence.", in: p, newConversation: true)
            state.record(what: "What is this project?", project: p.name, result: r)
            testing = false
        }
    }
}
