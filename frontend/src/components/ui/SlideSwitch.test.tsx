import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useState } from "react";
import { expect, it } from "vitest";
import { SlideSwitch } from "./SlideSwitch";

const OPTIONS = [
  { value: "light", label: "Light", face: "L" },
  { value: "system", label: "System", face: "S" },
  { value: "dark", label: "Dark", face: "D" },
];

function Harness() {
  const [value, setValue] = useState("light");
  return <SlideSwitch label="Theme" options={OPTIONS} value={value} onChange={setValue} />;
}

it("slides the knob to the position chosen and marks only that one", async () => {
  render(<Harness />);
  const knob = screen.getByRole("group", { name: "Theme" }).firstElementChild as HTMLElement;
  expect(knob.style.transform).toBe("translateX(0%)");
  await userEvent.click(screen.getByRole("button", { name: "Dark" }));
  expect(knob.style.transform).toBe("translateX(200%)");
  expect(screen.getByRole("button", { name: "Dark" })).toHaveAttribute("aria-pressed", "true");
  expect(screen.getByRole("button", { name: "Light" })).toHaveAttribute("aria-pressed", "false");
});
