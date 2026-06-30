import { useMemo, useState } from "react";

import { cn } from "@/shared/lib/cn";

interface TrainingCurvesChartProps {
    epochLosses: number[];
    epochAccuracies: number[];
    stepLosses?: number[][];
    stepAccuracies?: number[][];
    currentStepLosses?: number[];
    currentStepAccuracies?: number[];
    stepSpeeds?: number[][];
    currentStepSpeeds?: number[];
    currentSpeed?: number | null;
    className?: string;
}const WIDTH = 720;
const HEIGHT = 300;
const MARGIN = { top: 18, right: 52, bottom: 36, left: 52 };

// ---------------------------------------------------------------------------
// Shared SVG helpers
// ---------------------------------------------------------------------------

function buildPolyline(values: number[], min: number, max: number, count: number): string {
    if (count === 0) return "";
    const innerWidth = WIDTH - MARGIN.left - MARGIN.right;
    const innerHeight = HEIGHT - MARGIN.top - MARGIN.bottom;
    const range = max - min || 1;
    return values
        .map((v, i) => {
            const x = MARGIN.left + (count <= 1 ? innerWidth / 2 : (i / (count - 1)) * innerWidth);
            const y = MARGIN.top + (1 - (v - min) / range) * innerHeight;
            return `${x},${y}`;
        })
        .join(" ");
}

function buildYTicks(min: number, max: number, count = 5) {
    const innerHeight = HEIGHT - MARGIN.top - MARGIN.bottom;
    return Array.from({ length: count }, (_, i) => {
        const ratio = i / (count - 1);
        return {
            value: max - (max - min) * ratio,
            y: MARGIN.top + ratio * innerHeight,
        };
    });
}

function xLabel(index: number, count: number) {
    const innerWidth = WIDTH - MARGIN.left - MARGIN.right;
    return MARGIN.left + (count <= 1 ? innerWidth / 2 : (index / (count - 1)) * innerWidth);
}

// ---------------------------------------------------------------------------
// Epoch-level chart (loss + accuracy dual-axis)
// ---------------------------------------------------------------------------

function EpochChart({ epochLosses, epochAccuracies }: { epochLosses: number[]; epochAccuracies: number[] }) {
    const count = Math.max(epochLosses.length, epochAccuracies.length);
    const innerHeight = HEIGHT - MARGIN.top - MARGIN.bottom;

    const validLosses = epochLosses.filter(Number.isFinite);
    let minLoss = validLosses.length ? Math.min(...validLosses) : 0;
    let maxLoss = validLosses.length ? Math.max(...validLosses) : 1;
    if (minLoss === maxLoss) { const d = Math.max(0.1, Math.abs(minLoss) * 0.1); minLoss -= d; maxLoss += d; }

    const lossPoints = buildPolyline(epochLosses, minLoss, maxLoss, count);
    const accPoints = buildPolyline(epochAccuracies, 0, 1, count);
    const yTicks = buildYTicks(minLoss, maxLoss);

    if (count === 0) return <EmptyState />;

    return (
        <svg viewBox={`0 0 ${WIDTH} ${HEIGHT}`} className="h-auto min-w-[620px] w-full" role="img">
            <GridAndAxes yTicks={yTicks} innerHeight={innerHeight} />
            {/* right-axis accuracy labels */}
            {Array.from({ length: 11 }, (_, i) => i / 10).map((t) => (
                <text key={t} x={WIDTH - MARGIN.right + 8} y={MARGIN.top + (1 - t) * innerHeight + 4}
                    textAnchor="start" className="fill-[hsl(var(--muted-foreground))] text-[11px] font-mono">
                    {(t * 100).toFixed(0)}%
                </text>
            ))}
            <Polyline points={lossPoints} color="#0ea5e9" />
            <Polyline points={accPoints} color="#f59e0b" />
            {/* dots */}
            {epochLosses.map((v, i) => {
                const range = maxLoss - minLoss || 1;
                const cx = xLabel(i, count);
                const cy = MARGIN.top + (1 - (v - minLoss) / range) * innerHeight;
                return <circle key={i} cx={cx} cy={cy} r="2.5" fill="#0284c7" />;
            })}
            {epochAccuracies.map((v, i) => {
                const cx = xLabel(i, count);
                const cy = MARGIN.top + (1 - Math.max(0, Math.min(1, v))) * innerHeight;
                return <circle key={i} cx={cx} cy={cy} r="2.5" fill="#d97706" />;
            })}
            <XAxisLabels count={count} />
        </svg>
    );
}

// ---------------------------------------------------------------------------
// Step-level chart (single epoch, downsampled by interval)
// ---------------------------------------------------------------------------

function StepChart({ steps, accuracies, epochIndex, isLive }: { steps: number[]; accuracies: number[]; epochIndex: number; isLive?: boolean }) {
    const innerHeight = HEIGHT - MARGIN.top - MARGIN.bottom;
    const count = steps.length;

    const valid = steps.filter(Number.isFinite);
    let minV = valid.length ? Math.min(...valid) : 0;
    let maxV = valid.length ? Math.max(...valid) : 1;
    if (minV === maxV) { const d = Math.max(0.1, Math.abs(minV) * 0.1); minV -= d; maxV += d; }

    const points = buildPolyline(steps, minV, maxV, count);
    const accPoints = buildPolyline(accuracies, 0, 1, accuracies.length);
    const yTicks = buildYTicks(minV, maxV);

    const label = isLive ? "époque en cours" : `époque ${epochIndex + 1}`;

    if (count === 0) return <EmptyState label={`Aucune donnée d'étape pour ${label}.`} />;

    return (
        <svg viewBox={`0 0 ${WIDTH} ${HEIGHT}`} className="h-auto min-w-[620px] w-full" role="img">
            <GridAndAxes yTicks={yTicks} innerHeight={innerHeight} />
            {/* right-axis accuracy labels */}
            {Array.from({ length: 11 }, (_, i) => i / 10).map((t) => (
                <text key={t} x={WIDTH - MARGIN.right + 8} y={MARGIN.top + (1 - t) * innerHeight + 4}
                    textAnchor="start" className="fill-[hsl(var(--muted-foreground))] text-[11px] font-mono">
                    {(t * 100).toFixed(0)}%
                </text>
            ))}
            <Polyline points={points} color="#a855f7" />
            {accPoints && <Polyline points={accPoints} color="#f59e0b" />}
            {steps.map((v, i) => {
                const range = maxV - minV || 1;
                const cx = xLabel(i, count);
                const cy = MARGIN.top + (1 - (v - minV) / range) * innerHeight;
                return <circle key={i} cx={cx} cy={cy} r="2" fill="#9333ea" />;
            })}
            {accuracies.map((v, i) => {
                const cx = xLabel(i, accuracies.length);
                const cy = MARGIN.top + (1 - Math.max(0, Math.min(1, v))) * innerHeight;
                return <circle key={i} cx={cx} cy={cy} r="2.5" fill="#d97706" />;
            })}
            {/* x-axis: show step numbers sparsely */}
            {[0, Math.floor(count / 2), count - 1].filter((v, i, a) => a.indexOf(v) === i && v >= 0).map((idx) => (
                <text key={idx} x={xLabel(idx, count)} y={HEIGHT - 12} textAnchor="middle"
                    className="fill-[hsl(var(--muted-foreground))] text-[11px]">
                    S{idx + 1}
                </text>
            ))}
        </svg>
    );
}

// ---------------------------------------------------------------------------
// Speed chart (samples/sec per step)
// ---------------------------------------------------------------------------

function SpeedChart({ speeds, epochIndex, isLive }: { speeds: number[]; epochIndex: number; isLive?: boolean }) {
    const innerHeight = HEIGHT - MARGIN.top - MARGIN.bottom;
    const count = speeds.length;

    const valid = speeds.filter(Number.isFinite);
    let minV = valid.length ? Math.min(...valid) : 0;
    let maxV = valid.length ? Math.max(...valid) : 1;
    if (minV === maxV) { const d = Math.max(0.1, Math.abs(minV) * 0.1); minV -= d; maxV += d; }
    // don't let min go below zero for speed
    minV = Math.max(0, minV - (maxV - minV) * 0.1);

    const points = buildPolyline(speeds, minV, maxV, count);
    const yTicks = buildYTicks(minV, maxV);
    const label = isLive ? "époque en cours" : `époque ${epochIndex + 1}`;

    if (count === 0) return <EmptyState label={`Aucune donnée de vitesse pour ${label}.`} />;

    return (
        <svg viewBox={`0 0 ${WIDTH} ${HEIGHT}`} className="h-auto min-w-[620px] w-full" role="img">
            <GridAndAxes yTicks={yTicks} innerHeight={innerHeight} />
            <Polyline points={points} color="#10b981" />
            {speeds.map((v, i) => {
                const range = maxV - minV || 1;
                const cx = xLabel(i, count);
                const cy = MARGIN.top + (1 - (v - minV) / range) * innerHeight;
                return <circle key={i} cx={cx} cy={cy} r="2" fill="#059669" />;
            })}
            {/* x-axis: show step numbers sparsely */}
            {[0, Math.floor(count / 2), count - 1].filter((v, i, a) => a.indexOf(v) === i && v >= 0).map((idx) => (
                <text key={idx} x={xLabel(idx, count)} y={HEIGHT - 12} textAnchor="middle"
                    className="fill-[hsl(var(--muted-foreground))] text-[11px]">
                    S{idx + 1}
                </text>
            ))}
        </svg>
    );
}

// ---------------------------------------------------------------------------
// Shared primitives
// ---------------------------------------------------------------------------

function EmptyState({ label }: { label?: string }) {
    return (
        <p className="text-xs text-muted-foreground py-4">
            {label ?? "Aucune progression pour le moment. Lance un entraînement pour afficher la perte et l'exactitude."}
        </p>
    );
}

function GridAndAxes({ yTicks, innerHeight }: { yTicks: ReturnType<typeof buildYTicks>; innerHeight: number }) {
    return (
        <>
            {yTicks.map((tick, i) => (
                <g key={i}>
                    <line x1={MARGIN.left} y1={tick.y} x2={WIDTH - MARGIN.right} y2={tick.y}
                        stroke="hsl(var(--border))" strokeDasharray="4 4" strokeWidth="1" />
                    <text x={MARGIN.left - 8} y={tick.y + 4} textAnchor="end"
                        className="fill-[hsl(var(--muted-foreground))] text-[11px] font-mono">
                        {tick.value.toFixed(3)}
                    </text>
                </g>
            ))}
            <line x1={MARGIN.left} y1={MARGIN.top + innerHeight} x2={WIDTH - MARGIN.right} y2={MARGIN.top + innerHeight}
                stroke="hsl(var(--border))" strokeWidth="1.5" />
            <line x1={MARGIN.left} y1={MARGIN.top} x2={MARGIN.left} y2={MARGIN.top + innerHeight}
                stroke="hsl(var(--border))" strokeWidth="1.5" />
            <line x1={WIDTH - MARGIN.right} y1={MARGIN.top} x2={WIDTH - MARGIN.right} y2={MARGIN.top + innerHeight}
                stroke="hsl(var(--border))" strokeWidth="1.5" />
        </>
    );
}

function Polyline({ points, color }: { points: string; color: string }) {
    return (
        <polyline fill="none" stroke={color} strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" points={points} />
    );
}

function XAxisLabels({ count }: { count: number }) {
    const first = 1;
    const mid = Math.max(1, Math.ceil(count / 2));
    const last = count;
    return (
        <>
            <text x={xLabel(0, count)} y={HEIGHT - 12} textAnchor="middle" className="fill-[hsl(var(--muted-foreground))] text-[11px]">E{first}</text>
            {count > 2 && <text x={xLabel(Math.floor((count - 1) / 2), count)} y={HEIGHT - 12} textAnchor="middle" className="fill-[hsl(var(--muted-foreground))] text-[11px]">E{mid}</text>}
            {count > 1 && <text x={xLabel(count - 1, count)} y={HEIGHT - 12} textAnchor="middle" className="fill-[hsl(var(--muted-foreground))] text-[11px]">E{last}</text>}
        </>
    );
}

function LegendDot({ color, label }: { color: string; label: string }) {
    return (
        <span className="inline-flex items-center gap-1.5 text-muted-foreground">
            <span className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: color }} />
            {label}
        </span>
    );
}

// ---------------------------------------------------------------------------
// Main export
// ---------------------------------------------------------------------------

export function TrainingCurvesChart({
    epochLosses, epochAccuracies,
    stepLosses = [], stepAccuracies = [],
    currentStepLosses = [], currentStepAccuracies = [],
    stepSpeeds = [], currentStepSpeeds = [],
    currentSpeed,
    className,
}: TrainingCurvesChartProps) {
    const [tab, setTab] = useState<"epochs" | "steps" | "speed">("epochs");
    const [stepInterval, setStepInterval] = useState(1);
    // -1 means "current live epoch"
    const [epochIndex, setEpochIndex] = useState(-1);

    // Total available epochs including possibly-in-progress one
    const completedCount = stepLosses.length;
    // Show live epoch option when current epoch data exists
    const hasLive = currentStepLosses.length > 0;
    const hasLiveSpeed = currentStepSpeeds.length > 0;
    // The epoch to display: -1 → live, else index into stepLosses
    const isLive = epochIndex === -1;
    const clampedEpochIndex = isLive ? -1 : Math.min(epochIndex, Math.max(0, completedCount - 1));

    const rawLoss = isLive ? currentStepLosses : (stepLosses[clampedEpochIndex] ?? []);
    const rawAcc = isLive ? currentStepAccuracies : (stepAccuracies[clampedEpochIndex] ?? []);
    const rawSpeed = isLive ? currentStepSpeeds : (stepSpeeds[clampedEpochIndex] ?? []);

    const downsampledSteps = useMemo(() => {
        const interval = Math.max(1, stepInterval);
        if (interval === 1) return rawLoss;
        const out: number[] = [];
        for (let i = 0; i < rawLoss.length; i += interval) {
            const slice = rawLoss.slice(i, i + interval);
            out.push(slice.reduce((a, b) => a + b, 0) / slice.length);
        }
        return out;
    }, [rawLoss, stepInterval]);

    const downsampledAcc = useMemo(() => {
        const interval = Math.max(1, stepInterval);
        if (interval === 1) return rawAcc;
        const out: number[] = [];
        for (let i = 0; i < rawAcc.length; i += interval) {
            const slice = rawAcc.slice(i, i + interval);
            out.push(slice.reduce((a, b) => a + b, 0) / slice.length);
        }
        return out;
    }, [rawAcc, stepInterval]);

    const downsampledSpeed = useMemo(() => {
        const interval = Math.max(1, stepInterval);
        if (interval === 1) return rawSpeed;
        const out: number[] = [];
        for (let i = 0; i < rawSpeed.length; i += interval) {
            const slice = rawSpeed.slice(i, i + interval);
            out.push(slice.reduce((a, b) => a + b, 0) / slice.length);
        }
        return out;
    }, [rawSpeed, stepInterval]);

    const epochSelectorValue = isLive ? "live" : String(clampedEpochIndex + 1);
    const speedEpochCount = stepSpeeds.length;

    // Epoch selector used for both Steps and Speed tabs
    const EpochSelector = ({ liveData }: { liveData: boolean }) => (
        <label className="ml-auto flex items-center gap-1.5 text-muted-foreground">
            Époque
            <select
                value={epochSelectorValue}
                onChange={(e) => setEpochIndex(e.target.value === "live" ? -1 : Number(e.target.value) - 1)}
                className="rounded border border-border bg-background px-1.5 py-0.5 text-xs text-foreground"
            >
                {liveData && <option value="live">En direct</option>}
                {(tab === "speed" ? stepSpeeds : stepLosses).map((_, i) => (
                    <option key={i} value={String(i + 1)}>Époque {i + 1}</option>
                ))}
                {!liveData && (tab === "speed" ? speedEpochCount : completedCount) === 0 && <option value="live" disabled>Aucune donnée</option>}
            </select>
        </label>
    );

    const StepIntervalControl = () => (
        <label className="flex items-center gap-1.5 text-muted-foreground">
            Intervalle des étapes
            <input
                type="number"
                min={1}
                value={stepInterval}
                onChange={(e) => setStepInterval(Math.max(1, Number(e.target.value) || 1))}
                className="w-14 rounded border border-border bg-background px-1.5 py-0.5 text-xs text-foreground"
            />
        </label>
    );

    return (
        <div className={cn("space-y-3 rounded-md border border-border p-4", className)}>
            {/* Header + tabs */}
            <div className="flex flex-wrap items-center gap-3">
                <h4 className="mr-auto text-sm font-medium text-foreground">Courbes d'entraînement</h4>
                <div className="flex rounded-md border border-border text-xs overflow-hidden">
                    <button
                        className={cn("px-3 py-1 transition-colors", tab === "epochs" ? "bg-primary text-primary-foreground" : "hover:bg-muted")}
                        onClick={() => setTab("epochs")}
                    >
                        Époques
                    </button>
                    <button
                        className={cn("px-3 py-1 transition-colors border-l border-border", tab === "steps" ? "bg-primary text-primary-foreground" : "hover:bg-muted")}
                        onClick={() => setTab("steps")}
                    >
                        Étapes
                    </button>
                    <button
                        className={cn("px-3 py-1 transition-colors border-l border-border", tab === "speed" ? "bg-primary text-primary-foreground" : "hover:bg-muted")}
                        onClick={() => setTab("speed")}
                    >
                        Vitesse
                    </button>
                </div>
            </div>

            {/* Legend + controls */}
            <div className="flex flex-wrap items-center gap-3 text-xs">
                {tab === "epochs" && (
                    <>
                        <LegendDot color="#0ea5e9" label="Perte moyenne" />
                        <LegendDot color="#f59e0b" label="Exactitude test" />
                    </>
                )}
                {tab === "steps" && (
                    <>
                        <LegendDot color="#a855f7" label="Perte étape" />
                        <LegendDot color="#f59e0b" label="Exactitude sonde" />
                        <EpochSelector liveData={hasLive} />
                        <StepIntervalControl />
                    </>
                )}
                {tab === "speed" && (
                    <>
                        <LegendDot color="#10b981" label="Images / sec" />
                        {currentSpeed != null && (
                            <span className="ml-1 rounded bg-emerald-500/10 px-2 py-0.5 font-mono text-emerald-400">
                                {currentSpeed.toFixed(1)} s/s
                            </span>
                        )}
                        <EpochSelector liveData={hasLiveSpeed} />
                        <StepIntervalControl />
                    </>
                )}
            </div>

            {/* Chart */}
            <div className="w-full overflow-x-auto">
                {tab === "epochs" && (
                    <EpochChart epochLosses={epochLosses} epochAccuracies={epochAccuracies} />
                )}
                {tab === "steps" && (
                    <StepChart
                        steps={downsampledSteps}
                        accuracies={downsampledAcc}
                        epochIndex={clampedEpochIndex}
                        isLive={isLive}
                    />
                )}
                {tab === "speed" && (
                    <SpeedChart
                        speeds={downsampledSpeed}
                        epochIndex={clampedEpochIndex}
                        isLive={isLive}
                    />
                )}
            </div>
        </div>
    );
}
