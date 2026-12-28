# Política de Integrações Nativas com CRM e APIs

A arquitetura de ingestão da LeadPulse foi projetada para integração direta com os principais sistemas de relacionamento com clientes do mercado, oferecendo conectores nativos de webhooks para **HubSpot**, **Salesforce** e **Pipedrive**.

Por segurança e autenticidade, todos os webhooks recebidos exigem validação criptográfica de assinatura no cabeçalho HTTP por meio de algoritmo **HMAC-SHA256** utilizando segredo compartilhado configurado por ambiente. Requisições sem assinatura válida são rejeitadas com status HTTP 401. Além disso, o processamento adota chaves idempotentes baseadas em `event_id` para evitar duplicidade de leads e reprocessamentos acidentais em caso de retentativas do CRM de origem.

Além dos webhooks de entrada, a plataforma disponibiliza endpoints REST padronizados para consulta de leads e busca semântica, bem como conectores **MCP** (Model Context Protocol) em modo somente leitura para que assistentes corporativos consultem políticas internas e o pipeline qualificado com segurança.
