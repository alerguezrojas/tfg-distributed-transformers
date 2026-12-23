import { expect, PANDA, test } from "./base";

const LIST = "/runs";

test("the filter of the list survives opening a run and coming back", async ({ page }) => {
  await page.goto(LIST);
  const search = page.getByRole("searchbox").first();
  await search.fill("vit_small");
  await expect(page).toHaveURL(/vit_small/);
  await page.locator(`a[href^="/runs/"]`).first().click();
  await expect(page).toHaveURL(/\/runs\/\d{8}_\d{6}/);
  await page.goBack();
  await expect(search).toHaveValue("vit_small");
});

test("a note is saved, and leaving with one unsaved asks first", async ({ page }) => {
  await page.goto(`/runs/${PANDA[0]}`);
  await page.getByRole("button", { name: "Add a note" }).click();
  await page.getByRole("textbox", { name: "Note" }).fill("First note");
  await page.getByRole("button", { name: "Save", exact: true }).click();
  await expect(page.getByText("First note")).toBeVisible();

  await page.getByRole("button", { name: "Edit the note" }).click();
  await page.getByRole("textbox", { name: "Note" }).fill("Second note");
  await page.getByRole("link", { name: "Models", exact: true }).click();
  await page.getByRole("button", { name: "Leave without saving" }).click();
  await expect(page).toHaveURL(/\/models/);
  await page.goto(`/runs/${PANDA[0]}`);
  await expect(page.getByText("First note")).toBeVisible();
});

test("a comparison is saved with a name and opened from the list", async ({ page }) => {
  await page.goto(`/compare?runs=${PANDA.join(",")}`);
  await page.getByRole("button", { name: "Save comparison" }).click();
  await page.getByLabel("Name of the comparison").fill("PANDA seeds");
  await page.getByRole("button", { name: "Save", exact: true }).click();
  await page.goto("/compare");
  await page.getByText("Saved comparisons (1)").click();
  await page.getByRole("link", { name: "PANDA seeds" }).click();
  for (const id of PANDA) await expect(page).toHaveURL(new RegExp(id));
});

test("the checkpoints of a run are deleted after confirming, and only once", async ({ page }) => {
  await page.goto("/disk");
  const remove = page.getByRole("button", { name: /^Delete the checkpoints of/ });
  await remove.click();
  await page.getByRole("button", { name: "Cancel" }).click();
  await expect(remove).toHaveCount(1);
  await remove.click();
  await page.getByRole("button", { name: "Delete for good" }).click();
  await expect(page.getByText(/^Checkpoints of .* deleted/)).toBeVisible();
  await expect(remove).toHaveCount(0);
});

test("the language changes and is remembered", async ({ page }) => {
  await page.goto("/disk");
  await page.getByRole("button", { name: "Español" }).click();
  await expect(page.getByRole("heading", { level: 1 })).toHaveText("Espacio");
  await page.reload();
  await expect(page.getByRole("heading", { level: 1 })).toHaveText("Espacio");
});

test("the predictor answers when a setting changes", async ({ page }) => {
  await page.goto("/predictor");
  const answer = page.waitForResponse((r) => r.url().includes("/api/predictor") && r.ok());
  await page.getByLabel(/batch/i).first().press("ArrowDown");
  await answer;
});
