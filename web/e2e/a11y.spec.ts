import AxeBuilder from "@axe-core/playwright";
import { expect, test, type Page } from "@playwright/test";
import { email, fixture, openDocuments, openNav, register, uploadPdf } from "./helpers";

async function expectClean(page: Page) {
  const results = await new AxeBuilder({ page }).analyze();
  const blocking = results.violations.filter((violation) => violation.impact === "serious" || violation.impact === "critical");
  expect(blocking, JSON.stringify(blocking, null, 2)).toEqual([]);
}

test("login and register have no serious accessibility violations", async ({ page }) => {
  await page.goto("/login");
  await expectClean(page);
  await page.goto("/register");
  await expectClean(page);
});

test("failed login moves focus to the error", async ({ page }) => {
  await page.goto("/login");
  await page.getByLabel("Email").fill("nobody@example.com");
  await page.getByLabel("Password").fill("wrong-password-1");
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(page.getByRole("alert")).toBeFocused();
});

test("documents, ask, activity, and settings stay accessible", async ({ page }, testInfo) => {
  test.skip(testInfo.project.name !== "desktop", "axe sweep runs once");
  await register(page, email("a11y"));
  await openDocuments(page);
  await expect(page.getByLabel("PDF file")).toBeVisible();
  await expect(page.getByLabel("Document status")).toBeVisible();
  await expectClean(page);

  await uploadPdf(page, fixture("sample.pdf"), "sample.pdf");
  await expectClean(page);

  await openNav(page, "Ask AI");
  await expect(page.getByRole("button", { name: "Ask" })).toBeVisible();
  await expectClean(page);
  await page.getByLabel("Question").fill("What does this document say about revenue [1]?");
  await page.getByRole("button", { name: "Ask" }).click();
  await expect(page.getByText("Generated answer")).toBeVisible();
  await expectClean(page);

  await openNav(page, "Activity");
  await expect(page.getByRole("heading", { name: "Activity", exact: true })).toBeVisible();
  await expectClean(page);

  await openNav(page, "Settings");
  await expect(page.getByRole("button", { name: "Log out" })).toBeVisible();
  await expectClean(page);
});
