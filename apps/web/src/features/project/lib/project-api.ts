import { apiFetch, apiUrl } from "@/shared/lib/http";
import type {
    JobControlResponse,
    JobKind,
    JobPreset,
    JobState,
    ProjectResults,
    ProjectStatus,
} from "@/shared/lib/types";

export interface StartJobPayload {
    kind: JobKind;
    preset: JobPreset;
    settings?: Record<string, unknown>;
    output_path?: string | null;
}

export function getJobState() {
    return apiFetch<JobState>("/api/jobs/state");
}

export function startProjectJob(payload: StartJobPayload) {
    return apiFetch<JobControlResponse>("/api/jobs/start", {
        method: "POST",
        body: JSON.stringify(payload),
    });
}

export function stopProjectJob() {
    return apiFetch<JobControlResponse>("/api/jobs/stop", { method: "POST" });
}

export function getProjectStatus() {
    return apiFetch<ProjectStatus>("/api/project/status");
}

export function getProjectResults() {
    return apiFetch<ProjectResults>("/api/project/results");
}

export function projectJobEventsUrl(lastEventId = 0) {
    return apiUrl(`/api/jobs/events?last_event_id=${lastEventId}`);
}
