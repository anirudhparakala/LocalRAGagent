import { useState } from "react";
import SourceList from "./SourceList";
import URLIngestField from "./URLIngestField";
import FileUploadZone from "./FileUploadZone";
import JobBanner from "./JobBanner";
import type { SourceRecord } from "../api/types";

interface Props {
  ckbId: string;
  sources: SourceRecord[];
  refetchSources: () => void;
  refetchSummary: () => void;
}

export default function SourcesTab({
  ckbId,
  sources,
  refetchSources,
  refetchSummary,
}: Props) {
  const [activeJob, setActiveJob] = useState<{
    jobId: string;
    ckbId: string;
  } | null>(null);

  return (
    <div className="flex flex-col gap-6">
      {activeJob && (
        <JobBanner
          activeJob={activeJob}
          setActiveJob={setActiveJob}
          refetchSources={refetchSources}
          refetchSummary={refetchSummary}
        />
      )}

      <URLIngestField
        ckbId={ckbId}
        activeJob={activeJob}
        setActiveJob={setActiveJob}
      />

      <FileUploadZone
        ckbId={ckbId}
        activeJob={activeJob}
        setActiveJob={setActiveJob}
      />

      <div>
        <h3 className="text-zinc-500 text-xs uppercase tracking-widest mb-3">
          Sources
        </h3>
        <SourceList
          ckbId={ckbId}
          sources={sources}
          activeJob={activeJob}
          refetchSources={refetchSources}
        />
      </div>
    </div>
  );
}
