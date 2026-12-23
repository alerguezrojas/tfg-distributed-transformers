import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { api } from "../../lib/api";
import { exampleUrl } from "../../lib/datasets";
import { Picture } from "./Picture";

/** An example of a dataset (its middle class), filling its box; nothing while it is unknown or its images
 * are not on this machine. */
export function DatasetPicture({ dataset }: { dataset: string }) {
  const { data } = useQuery({ queryKey: ["datasets"], queryFn: api.datasets, staleTime: 300_000, retry: false });
  const [failed, setFailed] = useState("");
  const card = data?.find((d) => d.name === dataset);
  if (!card?.present || failed === dataset) return null;
  return <Picture key={dataset} src={exampleUrl(dataset, Math.floor(card.n_classes / 2))} onError={() => setFailed(dataset)} />;
}
