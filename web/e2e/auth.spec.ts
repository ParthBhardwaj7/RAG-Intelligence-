import { expect, test } from "@playwright/test";
import { email, password, register } from "./helpers";

test("unauthenticated routes redirect to login", async ({ page }) => {
  for (const path of ["/", "/documents", "/ask", "/settings"]) {
    await page.goto(path);
    await expect(page).toHaveURL(/\/login/);
  }
});

test("register, reject bad credentials, and keep the session out after logout", async ({ page }) => {
  const address = email("user");
  await register(page, address);
  await expect(page.getByText("Langfuse off")).toBeVisible();

  await page.getByRole("button", { name: "Log out" }).click();
  await expect(page).toHaveURL(/\/login/);
  await page.reload();
  await expect(page).toHaveURL(/\/login/);
  await page.goBack();
  await expect(page).toHaveURL(/\/login/);

  await page.getByLabel("Email").fill(address);
  await page.getByLabel("Password").fill("wrong-password-1");
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(page.getByRole("alert")).toHaveText("Incorrect email or password.");

  await page.getByLabel("Email").fill(email("missing"));
  await page.getByLabel("Password").fill("wrong-password-1");
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(page.getByRole("alert")).toHaveText("Incorrect email or password.");
});

test("duplicate email and invalid registration fields stay on the form", async ({ page }) => {
  const address = email("dup");
  await register(page, address);
  await page.goto("/register");
  await page.getByLabel("Email").fill(address);
  await page.getByLabel("Password").fill(password);
  await page.getByRole("button", { name: "Create account" }).click();
  await expect(page.getByRole("alert")).toContainText(/already exists/i);
  await expect(page).toHaveURL(/\/register/);

  await page.getByLabel("Email").fill("not-an-email");
  await page.getByLabel("Password").fill(password);
  await page.getByRole("button", { name: "Create account" }).click();
  await expect(page).toHaveURL(/\/register/);
  const invalidEmail = await page.getByLabel("Email").evaluate((el: HTMLInputElement) => el.validity.typeMismatch);
  expect(invalidEmail).toBe(true);

  await page.getByLabel("Email").fill(email("short"));
  await page.getByLabel("Password").fill("short");
  await page.getByRole("button", { name: "Create account" }).click();
  await expect(page).toHaveURL(/\/register/);
  const tooShort = await page.getByLabel("Password").evaluate((el: HTMLInputElement) => el.validity.tooShort);
  expect(tooShort).toBe(true);
});

test("a garbage token is cleared on the next API call", async ({ page }) => {
  await register(page, email("token"));
  await page.evaluate(() => sessionStorage.setItem("rag_token", "not-a-real-jwt"));
  await page.reload();
  await expect(page).toHaveURL(/\/login/);
});

test("an unknown route returns a signed-in user to the overview", async ({ page }) => {
  await register(page, email("missing-route"));
  await page.goto("/does-not-exist");
  await expect(page.getByRole("heading", { name: "Overview" })).toBeVisible();
});

test("desktop sidebar is visible without the menu button", async ({ page }, testInfo) => {
  test.skip(testInfo.project.name !== "desktop", "desktop shell only");
  await register(page, email("desktop"));
  await expect(page.getByRole("button", { name: "Menu" })).toBeHidden();
  await expect(page.getByRole("link", { name: "Documents" })).toBeVisible();
  await expect(page.getByRole("link", { name: "Settings" })).toBeVisible();
});

test("mobile menu opens every section and then closes", async ({ page }, testInfo) => {
  test.skip(testInfo.project.name !== "mobile", "mobile shell only");
  await register(page, email("mobile"));
  const sections: Array<[string, string]> = [
    ["Documents", "Documents"],
    ["Ask AI", "Ask AI"],
    ["Retrieval Explorer", "Retrieval Explorer"],
    ["Evaluation Lab", "Evaluation Lab"],
    ["Activity", "Activity"],
    ["Usage and Cost", "Usage and cost"],
    ["System Health", "System health"],
    ["Settings", "Settings"],
    ["Overview", "Overview"],
  ];
  for (const [link, heading] of sections) {
    await page.getByRole("button", { name: "Menu" }).click();
    await page.getByRole("link", { name: link }).click();
    await expect(page.getByRole("heading", { name: heading, exact: true })).toBeVisible();
  }
});
