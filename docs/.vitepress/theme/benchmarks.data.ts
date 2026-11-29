// Benchmark results produced by `benchmarks/` at the root of the repository,
// one JSON file per dataset and task (format_version 1). The page shows an
// empty state until results exist; numbers are never written by hand.
import { readFileSync } from 'node:fs'

export interface BenchmarkResult {
  method: string
  label?: string
  family: string
  source: 'run' | 'reported'
  reference?: string
  score_mean: number
  score_std?: number | null
  fit_seconds?: number | null
  peak_memory_mb?: number | null
  n_features?: number | null
  params?: { splits_digest?: string; [name: string]: unknown }
}

export interface Benchmark {
  format_version: number
  dataset: {
    name: string
    display_name?: string
    task: string
    source?: string
    url?: string
    n_entities?: number
    // Samples of the task; more than n_entities when an entity has several cutoffs.
    n_samples?: number
    tables: { name: string; rows: number; columns: number }[]
  }
  metric: { name: string; higher_is_better: boolean }
  protocol: { split: string; n_splits?: number; seeds?: number[] | number; notes?: string | string[] }
  environment: { sklink_version?: string; cpu?: string; date?: string }
  results: BenchmarkResult[]
  // The same task refitted on train + val (benchmarks/results/train-val/), when published.
  trainVal?: Benchmark
}

declare const data: Benchmark[]
export { data }

const key = (b: Benchmark) => `${b.dataset.name}/${b.dataset.task}`

export default {
  watch: ['../../../benchmarks/results/*.json', '../../../benchmarks/results/train-val/*.json'],
  load(files: string[]): Benchmark[] {
    const read = (file: string) => JSON.parse(readFileSync(file, 'utf8')) as Benchmark
    const isTrainVal = (file: string) => /[\\/]train-val[\\/]/.test(file)
    const trainVal = new Map(
      files
        .filter(isTrainVal)
        .map(read)
        .filter((b) => b.format_version === 1)
        .map((b) => [key(b), b]),
    )
    return files
      .filter((file) => !isTrainVal(file))
      .map(read)
      .filter((b) => b.format_version === 1)
      .map((b) => ({ ...b, trainVal: trainVal.get(key(b)) }))
      .sort((a, b) => (a.dataset.display_name ?? a.dataset.name).localeCompare(b.dataset.display_name ?? b.dataset.name))
  },
}
