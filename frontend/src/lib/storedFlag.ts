// A yes/no choice of the reader that is kept between visits (a folded block, for example).
import { useCallback, useState } from "react";

const PREFIX = "paravit.ui.";

const store = (): Storage | null => {
  try {
    return typeof localStorage === "object" ? localStorage : null;
  } catch {
    return null; // storage blocked by the browser
  }
};

/** The flag saved under ``key`` (``fallback`` when there is none or the storage is not available). */
export function readFlag(storage: Pick<Storage, "getItem"> | null, key: string, fallback: boolean): boolean {
  try {
    const raw = storage?.getItem(PREFIX + key);
    return raw === "1" ? true : raw === "0" ? false : fallback;
  } catch {
    return fallback;
  }
}

export function writeFlag(storage: Pick<Storage, "setItem"> | null, key: string, value: boolean): void {
  try {
    storage?.setItem(PREFIX + key, value ? "1" : "0");
  } catch {
    // The choice is kept for this visit only.
  }
}

/** The flag saved under ``key`` in this browser, read now (outside React). */
export function storedFlag(key: string, fallback: boolean): boolean {
  return readFlag(store(), key, fallback);
}

/** ``[value, set]`` like ``useState``, remembered in ``localStorage`` under ``key``. */
export function useStoredFlag(key: string, fallback: boolean): [boolean, (value: boolean) => void] {
  const [value, setValue] = useState(() => readFlag(store(), key, fallback));
  const set = useCallback(
    (next: boolean) => {
      setValue(next);
      writeFlag(store(), key, next);
    },
    [key],
  );
  return [value, set];
}
