import { expect, test, type Page } from "@playwright/test";
import { email, fixture, noHorizontalOverflow, openDocuments, openNav, register, uploadPdf } from "./helpers";

async function asked(page: Page) {
  await register(page, email("studio"));
  await openDocuments(page);
  await uploadPdf(page, fixture("sample.pdf"), "sample.pdf");
  await openNav(page, "Ask AI");
  await page.getByLabel("Question").fill("What does this document say about revenue [1]?");
  await page.getByRole("button", { name: "Ask" }).click();
  await expect(page.getByText("Generated answer")).toBeVisible();
}

test("overview counts include the uploaded document and the question", async ({ page }) => {
  await asked(page);
  await openNav(page, "Overview");
  const metric = (label: string) =>
    page.locator("div.text-xs.uppercase", { hasText: new RegExp(`^${label}$`) }).locator("..").locator(".text-2xl");
  await expect(metric("Documents")).toHaveText("1");
  await expect(metric("Ready")).toHaveText("1");
  await expect(metric("Queries")).toHaveText("1");
  await expect(page.getByText("sample.pdf")).toBeVisible();
});

test("retrieval explorer shows dense, keyword, and fused stages", async ({ page }) => {
  await asked(page);
  await openNav(page, "Retrieval Explorer");
  await page.getByRole("button", { name: "sample.pdf", exact: true }).click();
  for (const strategy of ["hybrid", "dense", "keyword"]) {
    await page.getByLabel("Retrieval strategy").selectOption(strategy);
    await page.getByRole("button", { name: "Inspect" }).click();
    await expect(page.getByRole("heading", { name: "dense" })).toBeVisible();
    await expect(page.getByRole("heading", { name: "keyword" })).toBeVisible();
    await expect(page.getByRole("heading", { name: "fused" })).toBeVisible();
  }
});

test("activity, usage, health, and settings render account data", async ({ page }) => {
  await register(page, email("quiet"));
  await openNav(page, "Activity");
  await expect(page.getByRole("heading", { name: "No activity" })).toBeVisible();

  await openDocuments(page);
  await uploadPdf(page, fixture("sample.pdf"), "sample.pdf");
  await openNav(page, "Ask AI");
  await page.getByLabel("Question").fill("What was the revenue figure?");
  await page.getByRole("button", { name: "Ask" }).click();
  await expect(page.getByText("Generated answer")).toBeVisible();

  await openNav(page, "Activity");
  const question = page.getByRole("cell", { name: "What was the revenue figure?", exact: true });
  await expect(question).toBeVisible();
  await page.getByLabel("Filter activity").fill("revenue");
  await expect(question).toBeVisible();
  await page.getByLabel("Filter activity").fill("no-such-trace");
  await expect(page.getByRole("heading", { name: "No activity" })).toBeVisible();
  await page.getByLabel("Filter activity").fill("revenue");
  await question.click();
  await expect(page.getByRole("heading", { name: "Trace detail" })).toBeVisible();
  await expect(page.getByText(/Model/)).toBeVisible();
  await expect(page.getByText(/Tokens/)).toBeVisible();
  await expect(page.getByText(/none — Langfuse did not return an id/)).toBeVisible();

  await openNav(page, "Usage and Cost");
  await expect(page.getByRole("heading", { name: "Usage and cost" })).toBeVisible();
  await expect(page.getByText(/estimate/i).first()).toBeVisible();
  await expect(page.getByText("$0.000000").first()).toBeVisible();

  await openNav(page, "System Health");
  await expect(page.getByRole("heading", { name: "System health" })).toBeVisible();
  await expect(page.getByText(/Liveness is/)).toBeVisible();
  await expect(page.getByText(/Readiness is/)).toBeVisible();
  await expect(page.getByText("Traceback")).toHaveCount(0);

  await openNav(page, "Settings");
  const main = page.getByRole("main");
  await expect(main.getByText(/offline/i).first()).toBeVisible();
  await expect(main.getByText("Retrieval", { exact: true })).toBeVisible();
  await expect(main.getByText("Chunking", { exact: true })).toBeVisible();
  await expect(main.getByText("Rate limit", { exact: true })).toBeVisible();
  await expect(main.getByText(/not returned|process restart/i)).toBeVisible();
  await expect(page.getByText(/api_key|jwt_secret|gsk_|sk-/i)).toHaveCount(0);
});

test("evaluation lab lists reports and runs offline", async ({ page }, testInfo) => {
  test.skip(testInfo.project.name !== "desktop", "one offline eval run is enough");
  test.setTimeout(180_000);
  await register(page, email("eval"));
  await openNav(page, "Evaluation Lab");
  await expect(page.getByRole("heading", { name: "Evaluation Lab" })).toBeVisible();
  await expect(page.getByText(/questions/)).toBeVisible();
  await page.getByRole("button", { name: /retrieval_eval\.json/ }).click();
  await expect(page.locator("pre")).toContainText("recall");
  await expect(page.getByRole("button", { name: "Run live" })).toBeDisabled();
  await expect(page.getByText(/Live runs need a configured chat provider/)).toBeVisible();
  await page.getByRole("button", { name: "Run offline" }).click();
  await expect(page.locator("pre")).toContainText("citation_precision", { timeout: 120_000 });
});

test("studio pages do not overflow", async ({ page }, testInfo) => {
  test.skip(testInfo.project.name !== "desktop", "both widths are checked in one browser");
  await register(page, email("layout"));
  for (const [link, heading] of [
    ["Overview", "Overview"],
    ["Documents", "Documents"],
    ["Ask AI", "Ask AI"],
    ["Activity", "Activity"],
  ] as const) {
    await page.setViewportSize({ width: 1280, height: 800 });
    await openNav(page, link);
    await expect(page.getByRole("heading", { name: heading, exact: true })).toBeVisible();
    await noHorizontalOverflow(page);
    await page.setViewportSize({ width: 390, height: 844 });
    await noHorizontalOverflow(page);
  }
});
