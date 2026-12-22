/** The URL keys of the 3D view. ``step``: training step (absent: the latest one); ``block``: the block
 * seen from inside, from 1 (absent: the whole network); ``op``: operation of the block, from 1;
 * ``at``: training step of its matrices. */
export const NET_PARAMS = ["step", "sample", "block", "head", "op", "at"] as const;
export type NetParam = (typeof NET_PARAMS)[number];
/** The ones no other mode uses: ``block``, ``head`` and ``sample`` mean the same in the X-ray. */
export const NET_ONLY_PARAMS: readonly NetParam[] = ["step", "op", "at"];
