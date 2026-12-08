# Starter kit for Session 2

This is the finished Session 1 project. You do not need your own Session 1 work.

1. Create an **empty** repository on your GitHub account (no README, no `.gitignore`).
2. In this folder:

   ```bash
   git init -b main
   git add -A
   git commit -m "chore: start from the session 1 starter kit"
   git remote add origin https://github.com/<your-user>/<your-repository>.git
   git push -u origin main
   pip install -e ".[dev,tracking]"
   make test
   python -m mlproject.train --smoke
   ```

3. Follow the Session 2 tutorial from its beginning (Part 1). You can delete this file afterwards.
