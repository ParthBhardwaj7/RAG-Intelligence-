import { expect, test } from "@playwright/test";
import { email, fixture, noHorizontalOverflow, openDocuments, openNav, register, uploadPdf } from "./helpers";

test("empty library shows the drop zone and no rows", async ({ page }) => {
  await register(page, email("empty-docs"));
  await openDocuments(page);
  await expect(page.getByText("Drop a PDF here or choose a file")).toBeVisible();
  await expect(page.getByRole("heading", { name: "No documents yet" })).toBeVisible();
  await expect(page.getByRole("link").filter({ hasText: ".pdf" })).toHaveCount(0);
});

test("upload, filter, sort, reject a bad file, and open chunks", async ({ page }) => {
  await register(page, email("docs"));
  await openDocuments(page);
  await uploadPdf(page, fixture("notes.pdf"), "notes.pdf");
  await uploadPdf(page, fixture("sample.pdf"), "sample.pdf");

  await page.getByLabel("Search filename").fill("sample");
  await expect(page.getByRole("link", { name: "sample.pdf" })).toBeVisible();
  await expect(page.getByRole("link", { name: "notes.pdf" })).toHaveCount(0);
  await page.getByLabel("Search filename").fill("no-such-file");
  await expect(page.getByRole("heading", { name: "No documents yet" })).toBeVisible();
  await expect(page.getByRole("alert")).toHaveCount(0);
  await page.getByLabel("Search filename").fill("");

  await page.getByLabel("Sort documents").selectOption("name");
  const names = await page.locator("a div.font-medium").allTextContents();
  expect(names.map((name) => name.trim())).toEqual(["notes.pdf", "sample.pdf"]);
  await page.getByLabel("Sort documents").selectOption("size");
  const bySize = await page.locator("a div.font-medium").allTextContents();
  expect(bySize[0]?.trim()).toBe("sample.pdf");
  await page.getByLabel("Sort documents").selectOption("newest");
  const newest = await page.locator("a div.font-medium").allTextContents();
  expect(newest[0]?.trim()).toBe("sample.pdf");

  await page.getByLabel("Document status").selectOption("READY");
  await expect(page.getByRole("link", { name: "sample.pdf" })).toBeVisible();
  await page.getByLabel("Document status").selectOption("");

  await page.locator("input[type=file]").setInputFiles({
    name: "not-a-pdf.pdf",
    mimeType: "application/pdf",
    buffer: Buffer.from("this is plain text"),
  });
  await expect(page.getByRole("alert")).toContainText(/not a valid PDF/i);

  await page.locator("input[type=file]").setInputFiles(fixture("sample.pdf"));
  await expect(page.getByText("That file is already in your library. Duplicate uploads return 409.")).toBeVisible();

  await page.getByRole("link", { name: "sample.pdf" }).click();
  await expect(page.getByRole("heading", { name: "sample.pdf" })).toBeVisible();
  await expect(page.getByText(/page \d+/).first()).toBeVisible();
  await expect(page.getByText(/Attempts/)).toBeVisible();
  await page.getByRole("button", { name: /#\d+ · page/ }).first().click();
  await expect(page.getByText(/revenue/i)).toBeVisible();
});

test("delete removes the document from the library and from Ask", async ({ page }) => {
  await register(page, email("delete"));
  await openDocuments(page);
  await uploadPdf(page, fixture("sample.pdf"), "sample.pdf");
  await page.getByRole("link", { name: "sample.pdf" }).click();
  page.once("dialog", (dialog) => dialog.accept());
  await page.getByRole("button", { name: "Delete" }).click();
  await expect(page.getByRole("heading", { name: "Documents", exact: true })).toBeVisible();
  await expect(page.getByRole("link", { name: "sample.pdf" })).toHaveCount(0);
  await openNav(page, "Ask AI");
  await expect(page.getByRole("button", { name: "sample.pdf" })).toHaveCount(0);
});

test("another tenant cannot see the uploaded filename", async ({ page, browser }) => {
  await register(page, email("owner"));
  await openDocuments(page);
  await uploadPdf(page, fixture("sample.pdf"), "sample.pdf");

  const other = await browser.newPage();
  await register(other, email("other"));
  await openDocuments(other);
  await expect(other.getByText("sample.pdf")).toHaveCount(0);
  await other.close();
  await noHorizontalOverflow(page);
});
