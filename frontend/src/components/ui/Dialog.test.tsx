import { render, screen } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import { Dialog } from "./Dialog";

it("comes back when the browser closes it and the answer is still no", async () => {
  const onCancel = vi.fn();
  render(<Dialog title="Question" actions={null} onCancel={onCancel} />);
  const box = screen.getByRole<HTMLDialogElement>("dialog");
  box.open = false; // what Chrome does at the third Escape
  box.dispatchEvent(new Event("close"));
  expect(onCancel).toHaveBeenCalledOnce();
  await vi.waitFor(() => expect(box.open).toBe(true));
});
