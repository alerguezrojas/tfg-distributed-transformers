/** The URL keys of the 3D view. ``step``: training step (absent: the latest one); ``stop``: stop of the
 * walk through the network, from 1 (absent: all of it); ``block``: the open block, from 1; ``op``: with
 * it the block is seen matrix by matrix, at that operation (0: all of them); ``at``: training step of
 * its matrices. */
export const NET_PARAMS = ["step", "sample", "stop", "block", "head", "op", "at"] as const;
export type NetParam = (typeof NET_PARAMS)[number];
/** The ones no other mode uses: ``block``, ``head`` and ``sample`` mean the same in the X-ray. */
export const NET_ONLY_PARAMS: readonly NetParam[] = ["step", "stop", "op", "at"];
