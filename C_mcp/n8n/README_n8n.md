# n8n avec l'outil MCP

## Lancement local avec Docker

```powershell
docker run --rm -it --name n8n -p 5678:5678 -v n8n_data:/home/node/.n8n docker.n8n.io/n8nio/n8n
```

Ouvrir `http://localhost:5678`, puis importer `My workflow.json` depuis ce dossier (menu **Import from File**). Le workflow relie **When chat message received** à **AI Agent**, avec **Groq Chat Model**, **Simple Memory** et **MCP Client Tool** connectés aux entrées dédiées de l'agent.

Créer ou sélectionner un credential Groq dans n8n et l'affecter au nœud **Groq Chat Model**. Le JSON exporté peut contenir un identifiant de credential propre à l'instance d'origine ; il ne remplace pas la configuration du credential local.

Lancer le serveur MCP depuis la racine du dépôt avant de tester le workflow :

```powershell
uv run python C_mcp/mcp_server.py
```

Dans **MCP Client Tool**, conserver le transport **Streamable HTTP** et l'URL `http://host.docker.internal:23000/mcp` lorsque n8n tourne dans Docker sous Windows ou macOS. Le workflow exporté est inactif ; vérifiez les credentials et le serveur avant de le tester dans n8n. La référence officielle n8n documente l'installation Docker et les nœuds d'agent et d'outil MCP : https://docs.n8n.io/.
