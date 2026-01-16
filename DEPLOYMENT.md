# Deployment Guide

This guide provides detailed instructions for deploying the ML/AI Mathematics Documentation Website to GitHub Pages.

## Table of Contents

1. [Prerequisites](#prerequisites)
2. [Repository Setup](#repository-setup)
3. [Automatic Deployment (Recommended)](#automatic-deployment-recommended)
4. [Manual Deployment](#manual-deployment)
5. [Custom Domain Setup](#custom-domain-setup)
6. [Troubleshooting](#troubleshooting)

---

## Prerequisites

Before deploying, ensure you have:

- A GitHub account
- A GitHub repository for this project
- Node.js (v18 or higher) installed locally
- Git installed and configured
- gh-pages package installed (already included in this project)

---

## Repository Setup

### 1. Initialize Git Repository

If you haven't already, initialize a git repository:

```bash
git init
git add .
git commit -m "Initial commit"
```

### 2. Create GitHub Repository

1. Go to [GitHub](https://github.com) and create a new repository
2. Name your repository (e.g., `ml_ai_math`)
3. Choose whether to make it public or private
4. Do NOT initialize with README, .gitignore, or license (we already have these)

### 3. Connect Local Repository to GitHub

```bash
git remote add origin https://github.com/yourusername/ml_ai_math.git
git branch -M main
git push -u origin main
```

Replace `yourusername` with your actual GitHub username.

### 4. Configure Base Path

Update the `base` path in [`vite.config.ts`](vite.config.ts:7) to match your repository name:

```typescript
base: '/ml_ai_math/', // Replace with your actual repository name
```

**Important**: Ensure the base path:
- Starts with a forward slash `/`
- Ends with a forward slash `/`
- Matches your repository name exactly

---

## Automatic Deployment (Recommended)

The project includes a GitHub Actions workflow that automatically deploys your site to GitHub Pages whenever you push to the `main` branch.

### 1. Configure GitHub Pages Settings

1. Go to your repository on GitHub
2. Click **Settings** → **Pages**
3. Under **Build and deployment** → **Source**, select **GitHub Actions**
4. Save the settings

### 2. Push to Main Branch

The workflow will automatically trigger on push to `main`:

```bash
git add .
git commit -m "Your commit message"
git push origin main
```

### 3. Monitor Deployment

1. Go to the **Actions** tab in your repository
2. Click on the **Deploy to GitHub Pages** workflow
3. View the workflow run to monitor deployment progress

### 4. Access Your Site

Once deployment is complete, your site will be available at:

```
https://yourusername.github.io/ml_ai_math/
```

### Manual Workflow Trigger

You can also trigger deployment manually without pushing code:

1. Go to the **Actions** tab
2. Select **Deploy to GitHub Pages** workflow
3. Click **Run workflow** → **Run workflow**

---

## Manual Deployment

If you prefer to deploy manually or need to deploy to a different branch:

### 1. Build the Project

```bash
npm run build
```

This creates an optimized production build in the `dist` directory.

### 2. Deploy to GitHub Pages

```bash
npm run deploy
```

This command:
- Builds the project (via the `predeploy` script)
- Deploys the `dist` directory to the `gh-pages` branch
- Pushes the branch to GitHub

### 3. Configure GitHub Pages

1. Go to your repository **Settings** → **Pages**
2. Under **Build and deployment** → **Source**, select **Deploy from a branch**
3. Select the `gh-pages` branch and `/ (root)` directory
4. Click **Save**

### 4. Access Your Site

Your site will be available at:

```
https://yourusername.github.io/ml_ai_math/
```

### Force Deployment

If you encounter issues, you can force deploy:

```bash
npm run deploy:force
```

---

## Custom Domain Setup

To use a custom domain with your GitHub Pages site:

### 1. Choose Your Domain

Decide on your custom domain (e.g., `docs.yourdomain.com` or `yourdomain.com`).

### 2. Configure DNS Records

#### For a subdomain (e.g., docs.yourdomain.com):

Add a **CNAME record** to your DNS settings:

| Type | Name | Value |
|------|------|-------|
| CNAME | docs | yourusername.github.io |

#### For a root domain (e.g., yourdomain.com):

Add the following records:

| Type | Name | Value |
|------|------|-------|
| A | @ | 185.199.108.153 |
| A | @ | 185.199.109.153 |
| A | @ | 185.199.110.153 |
| A | @ | 185.199.111.153 |

### 3. Create CNAME File

Create a `CNAME` file in the root of your repository with your custom domain:

```
docs.yourdomain.com
```

Or create it using the command line:

```bash
echo "docs.yourdomain.com" > CNAME
git add CNAME
git commit -m "Add custom domain"
git push origin main
```

### 4. Configure GitHub Pages

1. Go to repository **Settings** → **Pages**
2. Under **Custom domain**, enter your domain
3. Click **Save**
4. Optionally, check **Enforce HTTPS** (may take up to 24 hours)

### 5. Wait for DNS Propagation

DNS changes can take anywhere from a few minutes to 24 hours to propagate.

---

## Troubleshooting

### 404 Errors After Deployment

**Symptoms**: Pages show 404 Not Found errors.

**Solutions**:
1. Verify the `base` path in [`vite.config.ts`](vite.config.ts:7) matches your repository name exactly
2. Ensure the base path starts and ends with a forward slash: `/ml_ai_math/`
3. Clear your browser cache and try again
4. Check GitHub Pages settings to ensure the correct branch is selected

### Styles Not Loading

**Symptoms**: Page loads but appears unstyled.

**Solutions**:
1. Verify the `base` path is correct (including trailing slash)
2. Check the browser console for CSS file loading errors
3. Ensure all assets are properly referenced with the base path
4. Try a hard refresh (Ctrl+Shift+R or Cmd+Shift+R)

### GitHub Actions Workflow Fails

**Symptoms**: Deployment workflow fails in GitHub Actions.

**Solutions**:
1. Check the **Actions** tab for detailed error logs
2. Ensure Node.js version is compatible (v20 or higher)
3. Verify all dependencies are installed correctly
4. Check for TypeScript compilation errors
5. Ensure the workflow file has correct permissions

### Build Fails Locally

**Symptoms**: `npm run build` fails with errors.

**Solutions**:
1. Delete `node_modules` and `package-lock.json`
2. Reinstall dependencies: `npm install`
3. Check for TypeScript errors: `npx tsc --noEmit`
4. Verify all imports are correct
5. Check for missing dependencies in `package.json`

### Site Not Updating After Deployment

**Symptoms**: Changes don't appear after deployment.

**Solutions**:
1. Clear browser cache and hard refresh
2. Check GitHub Actions to ensure deployment completed successfully
3. Verify the correct branch was deployed
4. Wait a few minutes for GitHub Pages to propagate changes

### Custom Domain Not Working

**Symptoms**: Custom domain shows "Site not found" or DNS errors.

**Solutions**:
1. Verify DNS records are correctly configured
2. Use a DNS lookup tool to verify records are propagating
3. Ensure the CNAME file exists in the repository root
4. Check GitHub Pages settings for custom domain configuration
5. Allow up to 24 hours for DNS propagation

### Large Bundle Size

**Symptoms**: Slow loading times due to large JavaScript bundles.

**Solutions**:
1. The project already uses code splitting for vendor libraries
2. Check the `dist` directory size after build
3. Consider lazy loading for heavy components
4. Optimize images and other assets
5. Use the `preview:prod` script to test the production build locally

---

## Additional Resources

- [GitHub Pages Documentation](https://docs.github.com/en/pages)
- [Vite Deployment Guide](https://vitejs.dev/guide/static-deploy.html)
- [GitHub Actions Documentation](https://docs.github.com/en/actions)

---

## Deployment Checklist

Before deploying, ensure:

- [ ] Repository is initialized and pushed to GitHub
- [ ] `base` path in [`vite.config.ts`](vite.config.ts:7) is correct
- [ ] GitHub Pages is configured to use GitHub Actions
- [ ] All dependencies are installed (`npm install`)
- [ ] Build succeeds locally (`npm run build`)
- [ ] Preview works locally (`npm run preview:prod`)
- [ ] No TypeScript errors
- [ ] No ESLint errors
- [ ] All content files are properly formatted
- [ ] SEO metadata is configured (see [`index.html`](index.html))

---

## Support

If you encounter issues not covered in this guide:

1. Check the [GitHub Actions logs](https://docs.github.com/en/actions/monitoring-and-troubleshooting-workflows/using-workflow-run-logs)
2. Review the [GitHub Pages status](https://www.githubstatus.com/)
3. Open an issue in the repository
4. Consult the official documentation for [Vite](https://vitejs.dev/) and [GitHub Pages](https://docs.github.com/en/pages)
