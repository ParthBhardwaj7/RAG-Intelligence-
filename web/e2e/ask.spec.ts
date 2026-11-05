import { expect, test, type Page } from "@playwright/test";
import { email, fixture, openDocuments, openNav, register, uploadPdf } from "./helpers";

async function readyLibrary(page: Page) {
  await register(page, email("ask"));
  await openDocuments(page);
  await uploadPdf(page, fixture("sample.pdf"), "sample.pdf");
  await openNav(page, "Ask AI");
  await expect(page.getByRole("heading", { name: "Ask AI", exact: true })).toBeVisible();
}

test("ask stays disabled until there is a question", async ({ page }) => {
  await register(page, email("ask-empty"));
  await openNav(page, "Ask AI");
  await expect(page.getByText("No READY documents.")).toBeVisible();
  await expect(page.getByRole("button", { name: "Ask" })).toBeDisabled();
  await page.getByLabel("Question").fill("What is the weather on Mars tomorrow?");
  await page.getByRole("button", { name: "Ask" }).click();
  await expect(page.getByText("The documents do not contain enough evidence to answer this.")).toBeVisible();
});

test("scoped and unscoped questions return an answer with metadata", async ({ page }) => {
  await readyLibrary(page);
  const bodies: Array<{ document_ids: string[]; query: string }> = [];
  await page.route("**/api/v1/query", async (route) => {
    bodies.push(route.request().postDataJSON());
    await route.continue();
  });

  await page.getByRole("button", { name: "What are the key figures?" }).click();
  await expect(page.getByText("Generated answer")).toBeVisible();
  expect(bodies.at(-1)?.document_ids).toEqual([]);

  await page.getByRole("button", { name: "sample.pdf", exact: true }).click();
  await page.getByLabel("Question").fill("What does this document say about revenue [1]?");
  await page.getByRole("button", { name: "Ask" }).click();
  await expect(page.getByText("Generated answer")).toBeVisible();
  expect(bodies.at(-1)?.document_ids).toHaveLength(1);
  const evidence = page.getByRole("button", { name: /sample\.pdf · page/ });
  await expect(evidence).toBeVisible();
  await evidence.click();
  await expect(evidence).toHaveClass(/border-blue-700/);
  await expect(page.getByText("Latency")).toBeVisible();
  await expect(page.getByText("Tokens")).toBeVisible();
  await expect(page.getByText("Estimated cost")).toBeVisible();

  await page.getByRole("button", { name: "sample.pdf", exact: true }).click();
  await page.getByLabel("Question").fill("What is the weather on Mars tomorrow?");
  await page.getByRole("button", { name: "Ask" }).click();
  await expect(page.getByText("Generated answer")).toBeVisible();
  expect(bodies.at(-1)?.document_ids).toEqual([]);
});

test("the ask button is disabled while the request is in flight", async ({ page }) => {
  await readyLibrary(page);
  await page.route("**/api/v1/query", async (route) => {
    await new Promise((resolve) => setTimeout(resolve, 600));
    await route.continue();
  });
  await page.getByLabel("Question").fill("What was the revenue?");
  await page.getByRole("button", { name: "Ask" }).click();
  await expect(page.getByRole("button", { name: "Asking…" })).toBeDisabled();
  await expect(page.getByText("Generated answer")).toBeVisible();
});

test("an over-long question surfaces the API validation error", async ({ page }) => {
  await readyLibrary(page);
  await page.getByLabel("Question").fill("a".repeat(2001));
  await page.getByRole("button", { name: "Ask" }).click();
  await expect(page.getByRole("alert")).toContainText(/validation/i);
});
