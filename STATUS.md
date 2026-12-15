# STATUS — Arrakis Trainero

Atualizado em 2026-11-28.

## Feito

- **MiniMax H3-Image (33B DiT)** adicionado ao Arrakis Trainero:
  - Novo trainer `trainero/trainers/minimax_h3_diffsynth.py` (loop em 2 estágios no
    DiffSynth-Studio sobre `Comfy-Org/MiniMax-H3-Image` pruned BF16 + Qwen3-VL INT8 ConvRot +
    VAE + DeCFG Training Adapter `model_for_comfy_dit.safetensors`, fundido no treino e
    removido no sampling; chaves de LoRA no formato nativo do ComfyUI `diffusion_model.*`).
  - Preset `minimax-h3-image` registrado em `trainero/presets.py` e integrado em
    `trainero/training.py` (suporte a múltiplas `control_dirs` ordenadas `<Picture 1>`,
    `<Picture 2>`, ...).
  - **Dataset 3 multi-referência** (`build_ref_style_dataset` em `trainero/style_rush.py`):
    sem colagem lado a lado e sem máscara — `<Picture 1>` é uma imagem original no estilo alvo
    e `<Picture 2>` é a imagem convertida cujo conteúdo deve ser reconstruído no estilo alvo.
- **Prompts de conversão Style Rush reformulados (`RECIPE = 4`, `data/style_prompts.txt`):**
  - 72 estilos radicais focados em mudança estrutural real (geometria 3D, profundidade,
    silhueta e proporções), removendo filtros sutis e outros estilos parecidos de anime.
  - Estratificação determinística em `style_rush.py` garantindo ≥50% no grupo
    Minecraft/Voxel/Roblox/Bricks/Low-Poly/Blender Viewport (e ≥25% em Minecraft/Roblox/Voxel).
  - Semáforo no pós-processamento MKL (`post_sem = Semaphore(4)`) + checagem de tamanho > 0
    para evitar picos de RAM em VMs de 8 GB com muitos workers de rede.
- **Style Rush completo: `ohmyloven style` (MiniMax H3-Image)**, Modal, perfil
  `pammyrodriguessex`, A100-80GB, em `~/projects/modal_runs/ohmyloven/`.
  - Datasets: 207 estilo (213 legendadas de 240 via OpenRouter `muse-spark-1.3-contributor` +
    fallback `deepseek-v4.1-flash`, 6 em `val/`) + 100 conversão 1-ref (Atlas, GPT Image 2.6
    Flare low, limite pedido de 100, 0 recusas, 50% blocky/3D) + 80 conversão 2-ref (custo zero).
  - Treino parado pelo dono na época 5/6 (`step 1935`); checkpoints e testes em
    `huggingface.co/AdwolfCzar/ohmyloven-style-rush-h3-image`.
  - Custo Modal real (`modal billing report`, incluindo GPU + CPU/96 GB RAM): **US$ 9,74**
    (treino `v1` US$ 8,65 + smoke/download US$ 0,79 + 13 testes 2K/4K US$ 0,30; medidor só GPU:
    US$ 6,53) + Atlas Cloud ~US$ 0,95.
  - Validação fora do dataset em **2K (4 MP)** e **4K (16 MP)** com sampler oficial (6 passos,
    `distilled=True`, `cfg=1.0`, `tiling=True`, sem DeCFG): T2I excelente em 2K e 4K/16 MP;
    conversão 1-ref brilha em **4K/16 MP** (foto do castelo e floresta voxel estilo Minecraft
    reconstruídas por completo em anime pintado à mão), e 2-ref converte retratos reais para
    anime já em 2K. Recomendado: `checkpoints/step001935.safetensors` (época 5); alternativa:
    `checkpoints/step001548.safetensors` (época 4).
- **Style Rush `ohmyloven style` (MiniMax H3-Image) no `ostris/ai-toolkit`**, mesmo dataset,
  Modal A100-80GB, em `~/projects/modal_runs/ohmyloven/train_aitk/`.
  - Config vencedora: `arch: minimax_h3_image`, `assistant_lora_path` oficial do Ostris
    (`minimax_h3_image_training_adapter_v1.safetensors`), `ignore_if_contains: ["adaln_proj"]`,
    resolução nativa `1920x1088` (~2,1 MP), `num_repeats: 2` em `convert` e `ref_style`
    (207 / 200 / 160), `lr = 1.5e-4`, `timestep_type = shift`, `adamw8bit`, 1000 steps (~8,4 s/step).
  - Lições críticas registradas: (1) o `ai-toolkit` varre `folder_path` **recursivamente**,
    portanto `control/`/`control1/`/`control2/` precisam ficar em pastas irmãs fora de
    `folder_path` (senão contamina os targets); (2) usar `train.spawn()` em vez de `train.remote()`
    no `modal run --detach` evita que oscilações de DNS no cliente local cancelem o container.
  - Checkpoints, `README.md` e comparações em `huggingface.co/AdwolfCzar/ohmyloven-style-rush-h3-aitoolkit`
    (100% compatível com DiffSynth/ComfyUI, 208 tensores LoRA).
  - Custo Modal real da rodada AI Toolkit (`modal billing report`): **US$ 9,32** no treino limpo
    `v3` (1000 steps) + US$ 0,34 na bateria de 13 testes 2K/4K (16 MP) + US$ 0,76 smoke + US$ 5,54
    `v1` (cancelado por bug recursivo) + US$ 1,94 `v2` (caiu por DNS no step 175).
  - Resultado (lado a lado contra o DiffSynth): o AI Toolkit superou o DiffSynth em T2I 2K/4K,
    2-ref (reconstrução limpa de mãos de Playmobil → anime e foto de estúdio → anime) e limpeza
    de traço/pintura na conversão 1-ref em 4K/16 MP. Recomendado: `final.safetensors` (step 1000);
    alternativa: `checkpoints/step000800.safetensors` (step 800).
- **Style Rush v2 (`ohmyloven style`) — 4 datasets (30/30/20/20) + Fizgig na H100**, Modal,
  `~/projects/modal_runs/ohmyloven/train_fizgig/`.
  - Pipeline v2 adicionado ao `arrakis_trainero`: `build_ref_gen_dataset` (Dataset 3 —
    pipeline reverso com Haiku 5.5 BYOK + 4 receitas variadas), `build_ref_gen_styled_dataset`
    (Dataset 4 — reestilização radical das referências), `build_chroma_convert_pairs` (pares
    chroma key 75% magenta / 25% verde no Dataset 2), e apenas GPT Image 2.6 Flare (`$0.008/img`,
    sem fallback Nano Banana).
  - Dataset v2 limpo: 207 `target` + 114 `convert` (100 normais + 14 chroma key, `repeats=2`)
    + 103 `ref_gen` + 103 `ref_gen_styled` = **641 steps/época × 5 épocas = 3.205 steps**
    (Atlas Cloud gasto total v2: ~US$ 2,33).
  - Treino completo no **Fizgig** (`minimax_image`, `CAME 5e-5`, `EMA 0.98`, rank 32/32,
    `int8_convrot`, Fizgig Training Adapter, `torch.compile`, resolução ~2,1 MP) na Modal **H100**:
    `2,89 s/step`, VRAM pico 30,3 GB, `avr_loss` caiu de `0.288` para `0.236`, 5 épocas salvas
    (`ohmyloven_h3_fizgig-000001.safetensors` a `-000005.safetensors` + final em
    `A:\Training\ohmyloven_resultados\fizgig\checkpoints\`). Custo Modal H100: US$ 16,15 (`v1`) +
    US$ 0,93 (smoke/setup).

- **FLUX 3 Klein (base)** treinando no DiffSynth-Studio com o nosso loop
  (`trainero/trainers/flux3_diffsynth.py`): receita da BFL (rank 32/32, lr 1e-4,
  AdamW β 0.9/0.95, warmup ≤200), máscara na loss, chaves de LoRA no formato do ComfyUI,
  faixas de VRAM (bf16 ≥20 GB, offload ≥14 GB, fp8 abaixo). Cada sample imprime o tempo.
- **Style Rush com três datasets**:
  1. estilo: as suas imagens, caption = trigger + só a cena (quem, o quê, pose, roupa,
     objetos, cenário); luz, paleta e clima ficam com a trigger;
  2. conversão (Atlas Cloud): uma frase fixa para todos os itens;
  3. lado a lado (máscara na metade esquerda): a mesma frase do 2.
  Imagem recusada pelo modelo de conversão sai só dos datasets 2 e 3 (teste garante).
- Conversão no **Atlas Cloud**, padrão **GPT Image 2.6 Flare, quality low** (escolha do dono,
  ~US$0,80 por 100 imagens); seis modelos baratos no painel ⚙ com o custo de cada um.
- Recorte antes do envio + escala uniforme na volta: nada estica nem achata.
- ~80 estilos em `data/style_prompts.txt`, de famílias bem distantes, sem cor nem luz.
- Captioner (repo data_araknideo): os perfis de estilo (`generic-style`, `style-lora`,
  `anima-style`) não descrevem mais luz, paleta nem clima; chamadas ao OpenRouter pedem o
  provedor mais rápido (`provider.sort = throughput`).

- **Primeiro Style Rush completo: animeka style** (FLUX 3 Klein base), Modal, perfil
  `pammyrodriguessex`, L40S, fora deste repo: `~/projects/modal_runs/animeka/`.
  Datasets: 240 estilo + 240 conversão (Atlas, GPT Image 2.6 Flare low, 6 recusas) + 50 lado
  a lado; 6 épocas, 3180 steps, 2 h 15 min. Checkpoints em
  `huggingface.co/AdwolfCzar/animeka-style-rush-flux3-klein`; comparação em
  `modal_runs/animeka/train/compare_checkpoints.jpg`.
  - Custo: GPU US$4,40 (treino) + US$0,55 (smoke e a tentativa de LoRA comum parada) + Atlas
    ~US$1,97.
  - As amostras se estabilizam a partir da época 3; a conversão mantém cena e cores.
    Recomendado: `final.safetensors` (época 6); alternativa: `step001590` (época 3).

## Em andamento

- Nada.

## Não verificado ainda

- O LoRA do animeka fora das amostras fixas (prompts novos, conversão de imagens de outros
  estilos) no ComfyUI.

## Próximo

- Atlas: algumas previsões ficam presas até o limite de 600 s (2 de ~250; uma imagem com nudez
  falhou 3 vezes seguidas). Vale um limite menor por previsão.
- Captioner: uma chamada presa num provedor ainda espera o read timeout de 90 s antes de
  tentar de novo (2 de 19 imagens custaram ~5 min no fallback).

## Bloqueado

- Nada.

## Decisões do dono pendentes

- Nenhuma. (Do animeka sobrou só o volume Modal `flux3-models`, com os pesos do Klein base,
  mantido para o próximo treino.)
