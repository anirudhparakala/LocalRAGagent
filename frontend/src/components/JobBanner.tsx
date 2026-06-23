import { useEffect, useState } from "react";
import { get } from "../api/client";
import type { JobStatus } from "../api/types";

interface Props {
  activeJob: { jobId: string; ckbId: string };
  setActiveJob: (job: { jobId: string; ckbId: string } | null) => void;
  refetchSources: () => void;
  refetchSummary: () => void;
}

export default function JobBanner({
  activeJob,
  setActiveJob,
  refetchSources,
  refetchSummary,
}: Props) {
  const [job, setJob] = useState<JobStatus | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  useEffect(() => {
    const interval = setInterval(async () => {
      try {
        const data = await get<JobStatus>(
          `/api/ckbs/${activeJob.ckbId}/jobs/${activeJob.jobId}`
        );
        setJob(data);

        if (data.status === "done") {
          clearInterval(interval);
          refetchSources();
          refetchSummary();
          setActiveJob(null);
        } else if (data.status === "failed") {
          clearInterval(interval);
          if (data.error) {
            setErrorMsg(data.error);
            setTimeout(() => {
              refetchSources();
              refetchSummary();
              setActiveJob(null);
            }, 3000);
          } else {
            refetchSources();
            refetchSummary();
            setActiveJob(null);
          }
        }
      } catch {
        // polling errors are transient — keep trying
      }
    }, 1000);

    return () => clearInterval(interval);
  }, [activeJob, setActiveJob, refetchSources, refetchSummary]);

  if (errorMsg) {
    return (
      <div className="bg-red-400/10 border border-red-400/20 rounded-lg px-4 py-3 text-red-400 text-sm">
        Ingest failed: {errorMsg}
      </div>
    );
  }

  if (!job || job.status === "queued") {
    return (
      <div className="bg-zinc-900 border border-zinc-800 rounded-lg px-4 py-3 flex items-center gap-3 text-sm text-zinc-300">
        <span className="w-4 h-4 rounded-full border-2 border-zinc-700 border-t-zinc-300 animate-spin flex-shrink-0" />
        Preparing ingest…
      </div>
    );
  }

  if (job.status === "running") {
    return (
      <div className="bg-zinc-900 border border-zinc-800 rounded-lg px-4 py-3 flex flex-col gap-2">
        {job.sources_total > 0 ? (
          <>
            <div className="flex justify-between text-sm text-zinc-300">
              <span>
                Ingesting {job.sources_done} of {job.sources_total}…
              </span>
              {job.sources_failed > 0 && (
                <span className="text-red-400">
                  {job.sources_failed} failed
                </span>
              )}
            </div>
            <div className="w-full bg-zinc-800 rounded-full h-1.5">
              <div
                className="bg-white h-1.5 rounded-full transition-all"
                style={{
                  width: `${(job.sources_done / job.sources_total) * 100}%`,
                }}
              />
            </div>
          </>
        ) : (
          <div className="flex items-center gap-3 text-sm text-zinc-300">
            <span className="w-4 h-4 rounded-full border-2 border-zinc-700 border-t-zinc-300 animate-spin flex-shrink-0" />
            Ingesting…
          </div>
        )}
      </div>
    );
  }

  return null;
}
