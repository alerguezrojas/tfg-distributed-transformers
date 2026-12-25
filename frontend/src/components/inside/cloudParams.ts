/** The URL keys of the cloud. ``epoch``: absent, the latest one; ``pos``: the image that is followed (position
 * in the monitor set); ``by``: what the colour says; ``only``: the row of the legend that stands out. */
export type CloudParam = "epoch" | "pos" | "by" | "only";
/** The ones no other mode uses. */
export const CLOUD_ONLY_PARAMS: readonly CloudParam[] = ["pos", "by", "only"];
