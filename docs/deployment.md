# Deploy the live demo

The [root Dockerfile](../Dockerfile) packages the React build, the FastAPI API, and both inference checkpoints in one container. The app listens on the host-provided `PORT`, or port 8000 when run locally. Prediction requests use the same domain as the website.

## Railway

From the publication folder, commit and push the UI and deployment files.

```sh
git add .dockerignore Dockerfile README.md backend/serve.py docs/deployment.md frontend/
git commit -m "Prepare CardioSignal Studio live demo"
git push origin main
```

1. In Railway, add a service from a GitHub repository. Connect GitHub, grant the Railway app access to `Madhan14dev/cardiosignal-studio`, and select `main`. Leave the source directory at the root so Railway uses the root Dockerfile. [Railway service source and Dockerfiles](https://docs.railway.com/services)
2. Set the HTTP health check to `/health/`. In the service settings under **Networking → Public Networking**, select **Generate Domain** to get an HTTPS URL. [Railway health checks](https://docs.railway.com/deployments/healthchecks) · [Railway public networking](https://docs.railway.com/networking/public-networking)
3. Test the public URL in a signed-out browser. Run the synthetic example in both ECG Studio and PCG Studio. The GitHub repository can stay private while the demo URL is public.

The service runs CPU inference. Railway's Free plan limits a service to 0.5 GB of RAM. Check resource usage during both prediction workflows before sharing the demo. Railway lists Hobby at $5 per month with included usage and additional charges if usage exceeds that amount. [Railway plans](https://docs.railway.com/pricing/plans) · [Railway pricing](https://docs.railway.com/pricing)

## Attach the live URL to GitHub

Once the deployment works, copy its HTTPS URL into the **Website** field in the GitHub repository's **About** panel. The GitHub CLI can set the same field.

```sh
gh repo edit Madhan14dev/cardiosignal-studio --homepage "https://YOUR-DEMO-DOMAIN"
```

Add a `[Live demo](https://YOUR-DEMO-DOMAIN)` link near the top of the README as well. Share the live URL directly with recruiters who lack access to the private repository. [GitHub CLI repository settings](https://cli.github.com/manual/gh_repo_edit)
