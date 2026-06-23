import { apiFetch } from "@/shared/lib/http";
import type {
    AugmentRequest,
    AugmentResponse,
    ClassCountResult,
    DatasetInfo,
    ImageListRequest,
    ImageListResponse,
    PreprocessRequest,
    PreprocessResponse,
    ResolutionStats,
    ThumbnailResponse,
    XRayPredictRequest,
    XRayPredictResponse,
} from "@/shared/lib/types";

export async function fetchDatasets(): Promise<DatasetInfo[]> {
    return apiFetch<DatasetInfo[]>("/api/datasets");
}

export async function fetchChestXrayImages(req: ImageListRequest): Promise<ImageListResponse> {
    return apiFetch<ImageListResponse>("/api/chest-xray/images", {
        method: "POST",
        body: JSON.stringify(req),
    });
}

export async function fetchThumbnail(path: string, maxSize = 256): Promise<ThumbnailResponse> {
    return apiFetch<ThumbnailResponse>("/api/chest-xray/thumbnail", {
        method: "POST",
        body: JSON.stringify({ path, max_size: maxSize }),
    });
}

export async function predictChestXray(req: XRayPredictRequest): Promise<XRayPredictResponse> {
    return apiFetch<XRayPredictResponse>("/api/chest-xray/predict", {
        method: "POST",
        body: JSON.stringify(req),
    });
}

export async function augmentChestXray(req: AugmentRequest): Promise<AugmentResponse> {
    return apiFetch<AugmentResponse>("/api/chest-xray/augment", {
        method: "POST",
        body: JSON.stringify(req),
    });
}

export async function fetchChestXrayCounts(split: string): Promise<ClassCountResult[]> {
    return apiFetch<ClassCountResult[]>(`/api/chest-xray/counts?split=${encodeURIComponent(split)}`);
}

export async function fetchResolutionStats(): Promise<ResolutionStats> {
    return apiFetch<ResolutionStats>(`/api/chest-xray/resolution`);
}

export async function preprocessChestXray(req: PreprocessRequest): Promise<PreprocessResponse> {
    return apiFetch<PreprocessResponse>("/api/chest-xray/preprocess", {
        method: "POST",
        body: JSON.stringify(req),
    });
}
