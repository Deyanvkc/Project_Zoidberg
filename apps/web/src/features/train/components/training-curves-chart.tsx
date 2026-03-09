import { useMemo } from "react";

import { cn } from "@/shared/lib/cn";

interface TrainingCurvesChartProps {
  epochLosses: number[];
  epochAccuracies: number[];
  className?: string;
}

interface ComputedChart {
  count: number;
  innerWidth: number;
  innerHeight: number;
  lossPoints: string;
  accPoints: string;
  xForIndex?: (index: number) => number;
  lossYForValue?: (value: number) => number;
  accYForValue?: (value: number) => number;
  lossYTicks: Array<{ value: number; y: number }>;
}

const WIDTH = 720;
const HEIGHT = 300;
const MARGIN = { top: 18, right: 52, bottom: 36, left: 52 };

export function TrainingCurvesChart({ epochLosses, epochAccuracies, className }: TrainingCurvesChartProps) {
  const computed = useMemo<ComputedChart>(() => {
    const count = Math.max(epochLosses.length, epochAccuracies.length);
    const innerWidth = WIDTH - MARGIN.left - MARGIN.right;
    const innerHeight = HEIGHT - MARGIN.top - MARGIN.bottom;

    if (count === 0) {
      return {
        count,
        innerWidth,
        innerHeight,
        lossPoints: "",
        accPoints: "",
        lossYTicks: [],
      };
    }

    const validLosses = epochLosses.filter((value) => Number.isFinite(value));
    const fallbackMin = 0;
    const fallbackMax = 1;

    let minLoss = validLosses.length ? Math.min(...validLosses) : fallbackMin;
    let maxLoss = validLosses.length ? Math.max(...validLosses) : fallbackMax;

    if (minLoss === maxLoss) {
      const delta = Math.max(0.1, Math.abs(minLoss) * 0.1);
      minLoss -= delta;
      maxLoss += delta;
    }

    const xForIndex = (index: number) =>
      MARGIN.left + (count <= 1 ? innerWidth / 2 : (index / (count - 1)) * innerWidth);

    const lossYForValue = (value: number) => {
      const ratio = (value - minLoss) / (maxLoss - minLoss);
      return MARGIN.top + (1 - ratio) * innerHeight;
    };

    const accYForValue = (value: number) => {
      const clamped = Math.max(0, Math.min(1, value));
      return MARGIN.top + (1 - clamped) * innerHeight;
    };

    const lossPoints = epochLosses
      .map((value, index) => `${xForIndex(index)},${lossYForValue(value)}`)
      .join(" ");

    const accPoints = epochAccuracies
      .map((value, index) => `${xForIndex(index)},${accYForValue(value)}`)
      .join(" ");

    const tickCount = 5;
    const lossYTicks = Array.from({ length: tickCount }, (_, idx) => {
      const ratio = idx / (tickCount - 1);
      const value = maxLoss - (maxLoss - minLoss) * ratio;
      const y = MARGIN.top + ratio * innerHeight;
      return { value, y };
    });

    return {
      count,
      innerWidth,
      innerHeight,
      lossPoints,
      accPoints,
      xForIndex,
      lossYForValue,
      accYForValue,
      lossYTicks,
    };
  }, [epochAccuracies, epochLosses]);

  if (computed.count === 0) {
    return (
      <div className={cn("rounded-md border border-border p-4", className)}>
        <h4 className="mb-1 text-sm font-medium">Training Curves</h4>
        <p className="text-xs text-muted-foreground">
          No progression data yet. Start training to display loss and accuracy trends.
        </p>
      </div>
    );
  }

  const firstEpochLabel = 1;
  const midEpochLabel = Math.max(1, Math.ceil(computed.count / 2));
  const lastEpochLabel = computed.count;

  return (
    <div className={cn("space-y-3 rounded-md border border-border p-4", className)}>
      <div className="flex flex-wrap items-center gap-3 text-xs">
        <h4 className="mr-auto text-sm font-medium text-foreground">Training Curves</h4>
        <LegendDot color="#0ea5e9" label="Mean Loss" />
        <LegendDot color="#f59e0b" label="Test Accuracy" />
      </div>

      <div className="w-full overflow-x-auto">
        <svg
          viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
          className="h-auto min-w-[620px] w-full"
          role="img"
          aria-label="Training progression chart"
        >
          <rect x="0" y="0" width={WIDTH} height={HEIGHT} fill="transparent" />

          {computed.lossYTicks.map((tick, index) => (
            <g key={`grid-${index}`}>
              <line
                x1={MARGIN.left}
                y1={tick.y}
                x2={WIDTH - MARGIN.right}
                y2={tick.y}
                stroke="hsl(var(--border))"
                strokeDasharray="4 4"
                strokeWidth="1"
              />
              <text
                x={MARGIN.left - 8}
                y={tick.y + 4}
                textAnchor="end"
                className="fill-[hsl(var(--muted-foreground))] text-[11px] font-mono"
              >
                {tick.value.toFixed(3)}
              </text>
            </g>
          ))}

          {[0, 0.25, 0.5, 0.75, 1].map((accTick) => {
            const y = MARGIN.top + (1 - accTick) * computed.innerHeight;
            return (
              <text
                key={`acc-${accTick}`}
                x={WIDTH - MARGIN.right + 8}
                y={y + 4}
                textAnchor="start"
                className="fill-[hsl(var(--muted-foreground))] text-[11px] font-mono"
              >
                {(accTick * 100).toFixed(0)}%
              </text>
            );
          })}

          <line
            x1={MARGIN.left}
            y1={MARGIN.top + computed.innerHeight}
            x2={WIDTH - MARGIN.right}
            y2={MARGIN.top + computed.innerHeight}
            stroke="hsl(var(--border))"
            strokeWidth="1.5"
          />
          <line
            x1={MARGIN.left}
            y1={MARGIN.top}
            x2={MARGIN.left}
            y2={MARGIN.top + computed.innerHeight}
            stroke="hsl(var(--border))"
            strokeWidth="1.5"
          />
          <line
            x1={WIDTH - MARGIN.right}
            y1={MARGIN.top}
            x2={WIDTH - MARGIN.right}
            y2={MARGIN.top + computed.innerHeight}
            stroke="hsl(var(--border))"
            strokeWidth="1.5"
          />

          <polyline
            fill="none"
            stroke="#0ea5e9"
            strokeWidth="2.5"
            strokeLinecap="round"
            strokeLinejoin="round"
            points={computed.lossPoints}
          />

          <polyline
            fill="none"
            stroke="#f59e0b"
            strokeWidth="2.5"
            strokeLinecap="round"
            strokeLinejoin="round"
            points={computed.accPoints}
          />

          {epochLosses.map((value, index) => {
            if (typeof computed.xForIndex !== "function" || typeof computed.lossYForValue !== "function") {
              return null;
            }
            const cx = computed.xForIndex(index);
            const cy = computed.lossYForValue(value);
            return <circle key={`loss-${index}`} cx={cx} cy={cy} r="2.5" fill="#0284c7" />;
          })}

          {epochAccuracies.map((value, index) => {
            if (typeof computed.xForIndex !== "function" || typeof computed.accYForValue !== "function") {
              return null;
            }
            return (
              <circle
                key={`acc-${index}`}
                cx={computed.xForIndex(index)}
                cy={computed.accYForValue(value)}
                r="2.5"
                fill="#d97706"
              />
            );
          })}

          <text
            x={MARGIN.left}
            y={HEIGHT - 12}
            textAnchor="middle"
            className="fill-[hsl(var(--muted-foreground))] text-[11px]"
          >
            E{firstEpochLabel}
          </text>
          <text
            x={MARGIN.left + computed.innerWidth / 2}
            y={HEIGHT - 12}
            textAnchor="middle"
            className="fill-[hsl(var(--muted-foreground))] text-[11px]"
          >
            E{midEpochLabel}
          </text>
          <text
            x={WIDTH - MARGIN.right}
            y={HEIGHT - 12}
            textAnchor="middle"
            className="fill-[hsl(var(--muted-foreground))] text-[11px]"
          >
            E{lastEpochLabel}
          </text>
        </svg>
      </div>
    </div>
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
