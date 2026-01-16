# ML/AI Mathematics Documentation Website

A comprehensive documentation website for Machine Learning and Artificial Intelligence mathematics, built with Vite, React, and TypeScript.

## Overview

This project provides a structured, accessible resource for ML/AI engineers to learn and reference mathematical concepts across three difficulty levels:
- **Beginner**: Fundamental concepts and foundational mathematics
- **Intermediate**: Advanced topics and practical applications
- **Advanced**: Specialized topics and cutting-edge research

## Tech Stack

- **Framework**: Vite + React
- **Language**: TypeScript
- **Routing**: React Router
- **Markdown**: react-markdown with GFM support
- **Code Highlighting**: prism-react-renderer
- **Math Rendering**: KaTeX
- **Deployment**: GitHub Pages

## Project Structure

```
ml_ai_math/
├── src/
│   ├── components/       # Reusable UI components
│   │   ├── Header.tsx    # Site header with navigation
│   │   ├── Sidebar.tsx   # Navigation sidebar
│   │   └── Layout.tsx    # Main layout wrapper
│   ├── pages/            # Page components
│   │   ├── Home.tsx      # Landing page
│   │   ├── TopicPage.tsx # Individual topic page template
│   │   ├── beginner/     # Beginner category pages
│   │   ├── intermediate/ # Intermediate category pages
│   │   └── advanced/     # Advanced category pages
│   ├── content/          # Markdown content files
│   │   ├── beginner/
│   │   ├── intermediate/
│   │   └── advanced/
│   ├── utils/            # Helper functions
│   ├── assets/           # Images and diagrams
│   ├── App.tsx           # Main app with routing
│   └── App.css           # Global styles
├── docs/                 # Additional documentation
├── public/               # Static assets
├── vite.config.ts        # Vite configuration
├── package.json          # Dependencies and scripts
└── README.md             # This file
```

## Getting Started

### Prerequisites

- Node.js (v18 or higher)
- npm or yarn

### Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd ml_ai_math
```

2. Install dependencies:
```bash
npm install
```

### Development

Start the development server:
```bash
npm run dev
```

The application will be available at `http://localhost:5173`

### Building

Build for production:
```bash
npm run build
```

The optimized production files will be in the `dist` directory.

### Preview Production Build

Preview the production build locally:
```bash
npm run preview
```

## Deployment to GitHub Pages

### Initial Setup

1. **Update the `base` path** in [`vite.config.ts`](vite.config.ts:7) with your repository name:
```typescript
base: '/ml_ai_math/', // Replace with your actual repository name
```

2. **Configure GitHub Pages** in your repository settings:
   - Go to **Settings** → **Pages**
   - Set **Source** to **GitHub Actions**
   - The workflow will automatically deploy on push to `main` branch

### Automatic Deployment (Recommended)

The project includes a GitHub Actions workflow for automatic deployment:

1. **Push to main branch** - The workflow will automatically:
   - Build the project
   - Deploy to GitHub Pages
   - Make the site available at `https://yourusername.github.io/ml_ai_math/`

2. **Manual trigger** - You can also trigger deployment manually:
   - Go to **Actions** tab in your repository
   - Select **Deploy to GitHub Pages** workflow
   - Click **Run workflow**

### Manual Deployment

For manual deployment using gh-pages:

```bash
npm run deploy
```

This will:
- Build the project
- Push the `dist` folder to the `gh-pages` branch
- Make the site available at `https://yourusername.github.io/ml_ai_math/`

### Local Testing

Preview the production build locally before deploying:

```bash
npm run preview:prod
```

This builds the project and serves it locally at `http://localhost:4173`

### Troubleshooting Deployment Issues

**Issue: 404 errors after deployment**
- Ensure the `base` path in [`vite.config.ts`](vite.config.ts:7) matches your repository name exactly
- Check that GitHub Pages is configured to use the correct branch

**Issue: Styles not loading**
- Verify the `base` path includes trailing slash: `/ml_ai_math/`
- Clear browser cache and try again

**Issue: GitHub Actions workflow fails**
- Check the **Actions** tab for error logs
- Ensure Node.js version is compatible (v20 or higher)
- Verify all dependencies are installed correctly

**Issue: Custom domain not working**
- Ensure DNS records are properly configured
- Check that the CNAME file is in the repository root
- Allow up to 24 hours for DNS propagation

## Adding Content

### Creating Topics

1. Create markdown files in the appropriate [`src/content/`](src/content) directory:
   - Beginner topics: [`src/content/beginner/`](src/content/beginner)
   - Intermediate topics: [`src/content/intermediate/`](src/content/intermediate)
   - Advanced topics: [`src/content/advanced/`](src/content/advanced)

2. Update the category page to link to new topics

### Markdown Features

- **GFM Support**: Tables, task lists, strikethrough
- **Math**: Use LaTeX syntax with `$` for inline and `$$` for block math
- **Code Blocks**: Syntax highlighting with Prism

Example:
```markdown
# Linear Algebra

The dot product of two vectors $\mathbf{a}$ and $\mathbf{b}$:

$$
\mathbf{a} \cdot \mathbf{b} = \sum_{i=1}^{n} a_i b_i
$$

```python
import numpy as np
a = np.array([1, 2, 3])
b = np.array([4, 5, 6])
dot_product = np.dot(a, b)
```
```

## Customization

### Styling

Global styles are in [`src/App.css`](src/App.css). Modify to customize:
- Color scheme
- Typography
- Layout
- Responsive breakpoints

### Components

- [`src/components/Header.tsx`](src/components/Header.tsx): Site header
- [`src/components/Sidebar.tsx`](src/components/Sidebar.tsx): Navigation sidebar
- [`src/components/Layout.tsx`](src/components/Layout.tsx): Main layout

### Routing

Routes are defined in [`src/App.tsx`](src/App.tsx). Add new routes as needed.

## Scripts

- `npm run dev` - Start development server
- `npm run build` - Build for production
- `npm run preview` - Preview production build (without rebuilding)
- `npm run preview:prod` - Build and preview production build
- `npm run lint` - Run ESLint
- `npm run predeploy` - Build before deployment
- `npm run deploy` - Deploy to GitHub Pages (manual)
- `npm run deploy:force` - Force deploy to GitHub Pages

## License

MIT

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Support

For issues or questions, please open an issue on the repository.
