import AppIntents
import Foundation

// What Siri (and the Shortcuts app, and Spotlight) can ask llmcmd to do. Siri picks the action
// from what you say, using the phrases in LlmcmdShortcuts below.

// ---------------------------------------------------------------------------- projects
struct ProjectEntity: AppEntity {
    static var typeDisplayRepresentation = TypeDisplayRepresentation(name: "Project")
    static var defaultQuery = ProjectQuery()

    var id: String
    var name: String
    var path: String

    var displayRepresentation: DisplayRepresentation {
        DisplayRepresentation(title: "\(name)", subtitle: "\(path)")
    }

    init(_ p: Project) {
        id = p.id
        name = p.name
        path = p.path
    }

    var project: Project { Project(id: id, name: name, path: path) }
}

struct ProjectQuery: EntityStringQuery {
    func entities(for identifiers: [String]) async throws -> [ProjectEntity] {
        Prefs.projects.filter { identifiers.contains($0.id) }.map(ProjectEntity.init)
    }

    func entities(matching string: String) async throws -> [ProjectEntity] {
        let s = string.lowercased().trimmingCharacters(in: .whitespaces)
        return Prefs.projects.filter {
            $0.name.lowercased().contains(s) || s.contains($0.name.lowercased())
        }.map(ProjectEntity.init)
    }

    func suggestedEntities() async throws -> [ProjectEntity] {
        Prefs.projects.map(ProjectEntity.init)
    }
}

enum LlmcmdError: Error, CustomLocalizedStringResourceConvertible {
    case noProject

    var localizedStringResource: LocalizedStringResource {
        switch self {
        case .noProject:
            return "Which project? Add your project folders in the llmcmd menu bar settings, and pick a default one."
        }
    }
}

private func chosen(_ entity: ProjectEntity?) throws -> Project {
    if let entity { return entity.project }
    if let p = Prefs.defaultProject { return p }
    throw LlmcmdError.noProject
}

/// Siri's words for a text decided at run time.
private func dialog(_ text: String) -> IntentDialog {
    "\(text)"
}

@MainActor
private func remember(_ result: VoiceResult, _ what: String, _ project: Project) {
    AppState.shared.record(what: what, project: project.name, result: result)
}

// ---------------------------------------------------------------------------- ask
struct AskLlmcmd: AppIntent {
    static var title: LocalizedStringResource = "Ask llmcmd"
    static var description = IntentDescription(
        "Ask llmcmd about one of your projects. Your own model answers, and llmcmd may read and search the project's files.")
    static var openAppWhenRun: Bool = false

    @Parameter(title: "Question", requestValueDialog: "What do you want to ask?")
    var question: String

    @Parameter(title: "Project")
    var project: ProjectEntity?

    @Parameter(title: "Start a new conversation", default: false)
    var startOver: Bool

    static var parameterSummary: some ParameterSummary {
        Summary("Ask llmcmd \(\.$question) in \(\.$project)") {
            \.$startOver
        }
    }

    func perform() async throws -> some IntentResult & ReturnsValue<String> & ProvidesDialog {
        let p = try chosen(project)
        let q = question
        let fresh = startOver
        let task = Task { await Runner.shared.ask(q, in: p, newConversation: fresh) }
        if let r = await waitUpTo(Prefs.waitSeconds, for: task) {
            await remember(r, q, p)
            return .result(value: r.answer ?? r.speech, dialog: dialog(r.speech))
        }
        Task {
            let r = await task.value
            await remember(r, q, p)
            Notifier.post("llmcmd · \(p.name)", r.speech)
        }
        let wait = "Still working on that in \(p.name). I'll send a notification with the answer."
        return .result(value: wait, dialog: dialog(wait))
    }
}

// ---------------------------------------------------------------------------- plans
struct PlanStatus: AppIntent {
    static var title: LocalizedStringResource = "llmcmd plan status"
    static var description = IntentDescription("Where the plan of a project stands: steps done, the step in progress.")
    static var openAppWhenRun: Bool = false

    @Parameter(title: "Project")
    var project: ProjectEntity?

    static var parameterSummary: some ParameterSummary {
        Summary("Plan status of \(\.$project)")
    }

    func perform() async throws -> some IntentResult & ReturnsValue<String> & ProvidesDialog {
        let p = try chosen(project)
        let r = await Runner.shared.planStatus(in: p)
        return .result(value: r.speech, dialog: dialog(r.speech))
    }
}

struct ContinuePlan: AppIntent {
    static var title: LocalizedStringResource = "Continue the llmcmd plan"
    static var description = IntentDescription(
        "Carry on with a project's unfinished plan. Long work goes on in the background, and a notification tells you when it's done.")
    static var openAppWhenRun: Bool = false

    @Parameter(title: "Project")
    var project: ProjectEntity?

    static var parameterSummary: some ParameterSummary {
        Summary("Continue the plan of \(\.$project)")
    }

    func perform() async throws -> some IntentResult & ProvidesDialog {
        let p = try chosen(project)
        let status = await Runner.shared.planStatus(in: p)
        guard let plan = status.plan, plan.finished != true else {
            return .result(dialog: dialog(status.speech))
        }
        let task = Task { await Runner.shared.continuePlan(in: p) }
        if let r = await waitUpTo(Prefs.waitSeconds, for: task) {
            await remember(r, "continue the plan", p)
            return .result(dialog: dialog(r.speech))
        }
        Task {
            let r = await task.value
            await remember(r, "continue the plan", p)
            Notifier.post("llmcmd · \(p.name) plan", r.speech)
        }
        let done = plan.done ?? 0, total = plan.total ?? 0
        return .result(dialog: dialog(
            "Carrying on with the plan in \(p.name), \(done) of \(total) steps done. I'll let you know when it's finished."))
    }
}

// ---------------------------------------------------------------------------- control
struct StopLlmcmd: AppIntent {
    static var title: LocalizedStringResource = "Stop llmcmd"
    static var description = IntentDescription("Stop what llmcmd is doing for Siri. A plan is saved and can be continued.")
    static var openAppWhenRun: Bool = false

    func perform() async throws -> some IntentResult & ProvidesDialog {
        let n = Runner.shared.stopAll()
        return .result(dialog: dialog(n == 0 ? "llmcmd isn't doing anything right now."
                                                                   : "Stopped."))
    }
}

struct NewConversation: AppIntent {
    static var title: LocalizedStringResource = "New llmcmd conversation"
    static var description = IntentDescription("Forget the current voice conversation, so the next question starts fresh.")
    static var openAppWhenRun: Bool = false

    @Parameter(title: "Project")
    var project: ProjectEntity?

    func perform() async throws -> some IntentResult & ProvidesDialog {
        let p = try chosen(project)
        Runner.shared.forgetConversation(in: p)
        return .result(dialog: dialog("OK, starting over."))
    }
}

// ---------------------------------------------------------------------------- Siri phrases
struct LlmcmdShortcuts: AppShortcutsProvider {
    static var appShortcuts: [AppShortcut] {
        AppShortcut(intent: AskLlmcmd(), phrases: [
            "Ask \(.applicationName)",
            "Ask \(.applicationName) about \(\.$project)",
            "Ask \(.applicationName) in \(\.$project)",
            "Question for \(.applicationName)",
        ], shortTitle: "Ask", systemImageName: "bubble.left.and.text.bubble.right")
        AppShortcut(intent: PlanStatus(), phrases: [
            "\(.applicationName) plan status",
            "How is the \(.applicationName) plan going",
            "\(.applicationName) plan status of \(\.$project)",
        ], shortTitle: "Plan status", systemImageName: "list.bullet.clipboard")
        AppShortcut(intent: ContinuePlan(), phrases: [
            "Continue the plan in \(.applicationName)",
            "\(.applicationName) continue the plan",
            "\(.applicationName) continue the plan of \(\.$project)",
        ], shortTitle: "Continue plan", systemImageName: "play.circle")
        AppShortcut(intent: StopLlmcmd(), phrases: [
            "Stop \(.applicationName)",
        ], shortTitle: "Stop", systemImageName: "stop.circle")
        AppShortcut(intent: NewConversation(), phrases: [
            "New \(.applicationName) conversation",
            "Start over in \(.applicationName)",
        ], shortTitle: "New conversation", systemImageName: "plus.bubble")
    }
}
