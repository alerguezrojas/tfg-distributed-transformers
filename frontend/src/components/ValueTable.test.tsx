import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { ValueTable } from "./ValueTable";

const data = (n: number) => ({ header: ["Epoch", "Loss"], rows: Array.from({ length: n }, (_, i) => [String(i + 1), (1 / (i + 1)).toFixed(3)]) });

describe("ValueTable", () => {
  it("shows a short table whole, without a button and without a box that scrolls", () => {
    const { container } = render(<ValueTable data={data(12)} caption="Loss" />);
    expect(screen.getAllByRole("row")).toHaveLength(13);
    expect(screen.queryByRole("button")).not.toBeInTheDocument();
    expect(container.querySelector(".max-h-80")).toBeNull();
  });

  it("folds a long one to its first rows and opens it with the button", async () => {
    render(<ValueTable data={data(40)} caption="Loss" />);
    expect(screen.getAllByRole("row")).toHaveLength(11);
    await userEvent.click(screen.getByRole("button", { name: "Show all (40)" }));
    expect(screen.getAllByRole("row")).toHaveLength(41);
    await userEvent.click(screen.getByRole("button", { name: "Show fewer" }));
    expect(screen.getAllByRole("row")).toHaveLength(11);
  });
});
