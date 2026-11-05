import { expect, type Page } from "@playwright/test";
import path from "node:path";
import { fileURLToPath } from "node:url";

const fixtureDir = path.join(path.dirname(fileURLToPath(import.meta.url)), "fixtures");

export const password = "Sup3rSecretPass!";

export function email(prefix: string): string {
  return `${prefix}-${Date.now()}-${Math.random().toString(16).slice(2)}@example.com`;
}

export function fixture(name: string): string {
  return path.join(fixtureDir, name);
}

export async function register(page: Page, address: string, secret = password) {
  await page.goto("/register");
  await page.getByLabel("Email").fill(address);
  await page.getByLabel("Password").fill(secret);
  await page.getByRole("button", { name: "Create account" }).click();
  await expect(page.getByRole("heading", { name: "Overview" })).toBeVisible();
}

const headings: Record<string, string> = {
  Overview: "Overview",
  Documents: "Documents",
  "Ask AI": "Ask AI",
  "Retrieval Explorer": "Retrieval Explorer",
  "Evaluation Lab": "Evaluation Lab",
  Activity: "Activity",
  "Usage and Cost": "Usage and cost",
  "System Health": "System health",
  Settings: "Settings",
};

export async function openNav(page: Page, name: string) {
  const menu = page.getByRole("button", { name: "Menu" });
  if (await menu.isVisible()) {
    await menu.click();
  }
  await page.getByRole("link", { name, exact: true }).click();
  const heading = headings[name];
  if (heading) {
    await expect(page.getByRole("heading", { name: heading, exact: true })).toBeVisible();
  }
}

export async function openDocuments(page: Page) {
  await openNav(page, "Documents");
  await expect(page.getByRole("heading", { name: "Documents", exact: true })).toBeVisible();
}

export async function uploadPdf(page: Page, filePath: string, filename: string) {
  await page.locator("input[type=file]").setInputFiles(filePath);
  await expect(page.getByText(`${filename} accepted. Ingestion runs in the background.`)).toBeVisible();
  await expect(page.getByRole("link", { name: filename })).toBeVisible();
  await expect(page.getByRole("link", { name: filename }).getByText("READY")).toBeVisible({ timeout: 40_000 });
}

export async function noHorizontalOverflow(page: Page) {
  const overflow = await page.evaluate(
    () => document.documentElement.scrollWidth > document.documentElement.clientWidth + 1,
  );
  expect(overflow).toBe(false);
}
