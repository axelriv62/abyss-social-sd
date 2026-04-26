# Abyss Social - Stable Diffusion
*By LONGELIN Bylel, NOTTEAU Romain, RIVIERE Axel, TRIPOGNEZ Quentin (BUT3 APP)*

---

## Tasks

| Title                                                                         | Label               | Description                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | Author                                        |
|-------------------------------------------------------------------------------|---------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-----------------------------------------------|
| SD txt2img                                                                    | Génération d'images | "Développement de l'API pour le pipeline txt2img de Stable Diffusion (i.e., sans LoRA), que vous avez vu en cours. Par ailleurs, les modèles PeRFlow et InstaFlow, fournis sur Moodle, seront également testés."                                                                                                                                                                                                                                                                                  | [Romain](https://github.com/RomainNtu)        |
| SD txt2img avec LoRA                                                          | Génération d'images | "Développement de l'API pour le pipeline txt2img de Stable Diffusion en utilisant un fichier de LoRA. Quelques fichiers de LoRA vous seront fournis sur Moodle pour tester cette fonctionnalité."                                                                                                                                                                                                                                                                                                 | [Bylel](https://github.com/BylelLongelinBis)  |
| SD img2img                                                                    | Génération d'images | "Développement de l'API pour le pipeline img2img de Stable Diffusion. L'utilisateur doit vous fournir une image d'entrée."                                                                                                                                                                                                                                                                                                                                                                        | [Axel](https://github.com/axelriv62)          |
| SD inpainting                                                                 | Génération d'images | "Développement de l'API pour le pipeline inpainting de Stable Diffusion, que vous avez vu en cours. L'utilisateur doit vous fournir une image d'entrée. Par ailleurs, il doit soit vous fournir une image de masque, soit la dessiner directement dans l'interface graphique."                                                                                                                                                                                                                    | [Axel](https://github.com/axelriv62)          |
| SD txt2img avec interpolation                                                 | Génération d'images | "Développement de l'API pour le pipeline txt2img de Stable Diffusion en utilisant 3 techniques d'interpolation que vous avez vues en cours pour obtenir une animation simple."                                                                                                                                                                                                                                                                                                                    | [Quentin](https://github.com/quentinltg)      |
| Fine-tuning LoRA avec objets/animaux/visages                                  | Fine-tunning        | "**Fine-tuning LoRA avec objets :** Fine-tuning du modèle txt2img avec un objet de votre choix et obtention d'un fichier LoRA, comme vous avez vu en cours. Obtention de trois fichiers LoRA pour trois objets de votre choix.<br> **Fine-tuning LoRA avec visages :** Fine-tuning du modèle txt2img avec un visage ou une personne de votre choix et obtention d'un fichier LoRA, comme vous avez vu en cours. Obtention de trois fichiers LoRA pour trois visages ou personnes de votre choix." | [Romain](https://github.com/RomainNtu)        |
| Mise en place d'une base de données MongoDB                                   | Base de données     | "Stockage de toutes les données liées aux images générées dans une base de données MongoDB."                                                                                                                                                                                                                                                                                                                                                                                                      | [Quentin](https://github.com/quentinltg)      |
| Clustering des images                                                         | Utilitaires         | "Regroupement des images générées par similarité. Il faut d'abord calculer un score de similarité entre chaque paire d'images et puis appliquer une méthode de clustering."                                                                                                                                                                                                                                                                                                                       | [Quentin](https://github.com/quentinltg)      |
| Ingénierie de prompt                                                          | Utilitaires         | "Amélioration d'un texte avec l'ingéniérie de prompt pour avoir un prompt de qualité, ce qui permettra à Stable Diffusion de produire une image de qualité. Deux stratégies possibles : (1) simple avec des mots-clés (e.g. suppression des mots inutiles, ajout de mots-clés spécifiques, etc.), vous pouvez consulter ce lien qui peut vous inspirer dans votre ingéniérie de prompt, et (2) IA (i.e., un modèle qui convertit un texte en un prompt de qualité, comme celui-ci)."              | [Bylel](https://github.com/BylelLongelinBis)  |
| Classement d'images & galerie                                                 | Utilitaires         | "Création d'un nouvel onglet dans l'interface graphique pour visualiser les images déjà générées dans le passé. Puis, classement des images générées par qualité avec ce modèle d'IA."                                                                                                                                                                                                                                                                                                            | [Bylel](https://github.com/BylelLongelinBis)  |
| Génération automatique de masque pour le pipeline Inpainting                  | Utilitaires         | "Génération automatique d'une image de masque pour le pipeline inpainting de Stable Diffusion, comme vous l'avez vu dans le TP d'inpainting."                                                                                                                                                                                                                                                                                                                                                     | [Axel](https://github.com/axelriv62)          |
| Ajout des métadonnées & filigrane                                             | Utilitaires         | "Ajout des valeurs utilisées pour les paramètres de génération comme des méta-données dans l'image à générer. Ajout d'un texte ou d'un logo en filigrane (watermark en anglais) pour montrer que l'image est générée avec un outil d'IA."                                                                                                                                                                                                                                                         | [Axel](https://github.com/axelriv62)          |
| Bar de progression & système de cache pour tous les pipelines                 | Utilitaires         | "**Système de cache :** Renvoie des images que vous aurez générées au préalable avec votre système de génération en vérifiant le prompt et les paramètres de génération en entrée.<br> **Barre de progression :** Ajout d'une barre de progression dans tous les onglets de l'interface graphique pour montrer en temps réel l'état d'avancement d'une génération d'image."                                                                                                                       | [Romain](https://github.com/RomainNtu)        |
| Génération d'un avatar en respectant le flux de travail (frontend & backend)  | Génération d'images | "Création d'un nouvel onglet dans l'interface graphique pour effectuer la tâche de génération d'un avatar en utilisant des fonctionnalités déjà implémentées. Il faut demander à l'utilisateur quelques questions au début via un formulaire. L'avatar sera ensuite généré en fonction des réponses données (e.g., le style, comme un portrait ou une image en noir et blanc)."                                                                                                                   | [Quentin](https://github.com/quentinltg)      |
| Visualisation d'un post en respectant le flux de travail (backend & frontend) | Génération d'images | "Création d'un nouvel onglet dans l'interface graphique pour effectuer la tâche de visualisation d'un post en utilisant des fonctionnalités déjà implémentées. Il faut normalement traiter/améliorer le texte du post avec l'ingéniérie de prompt pour avoir un prompt de qualité, comme dans la fonctionnalité 9."                                                                                                                                                                               | [Bylel](https://github.com/BylelLongelinBis)  |
| Déploiement du service (Dockerfile, Nomad et GitLab CI)                       | Finalisation        | "Déploiement du service web sur l'infrastructure de l'IUT. Pour le service déployé (et uniquement pour celui-ci), vous pourrez simplement renvoyer des images que vous aurez générées au préalable avec votre système de cache."                                                                                                                                                                                                                                                                  | [Axel](https://github.com/axelriv62)          |

---

## Launch the service in local

### Requirements:
Make sure you have MongoDB installed and running on your machine before starting the service.
The default connection string is `mongodb://localhost:27017/abyss-social-sd`, but you can change it in the `src/user_consts.py` file if needed.

### Lauch the service:
To launch the service in local, follow the steps below:

1. Create a virtual environment and activate it:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

To run the full service with image generation capabilities, follow the step below:
2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

To run only the service without image generation capabilities with placeholder image, follow the step below:

2. Install the required dependencies:
   ```bash
      pip install -r requirements-mock.txt
      ```

3. Start the application:
   ```bash
   python src/app.py
   ```

After executing these commands, the service will be running and accessible on port 5005.<br>
You can access it by navigating to [localhost:5005](http://localhost:5005) in your web browser to use the UI or send API requests to the endpoints.

---

## Launch the service using Podman

To launch the service using Podman, you also got the same two possibilities:

### Run the full service with image generation capabilities:
To run the full service with image generation capabilities, follow the steps below:

1. Build the image using the provided ContainerFile:
   ```bash
   podman build -t abyss-social-sd:full --build-arg BUILD_TYPE=full .
   ```
2. Create a Podman pod to run the service and its dependencies:
   ```bash
    podman pod create --name abyss-social-sd-pod -p 5005:5005
    ```
3. Start a MongoDB container within the pod:
    ```bash
   podman run -d --pod abyss-social-sd-pod --name mongo mongo:latest
   ```
4. Run the container within the pod:
    ```bash
   podman run -d --pod abyss-social-sd-pod --name abyss-social-sd -e MOCK_MODE=false abyss-social-sd:full
   ```
   
### Run only the service without image generation capabilities (mocked responses):
To run only the service without image generation capabilities with placeholder image, follow the steps below:

1. Build the image using the provided ContainerFile:
   ```bash
   podman build -t abyss-social-sd:mock --build-arg BUILD_TYPE=mock .
   ```
2. Create a Podman pod to run the service and its dependencies:
   ```bash
    podman pod create --name abyss-social-sd-pod -p 5005:5005
    ```
3. Start a MongoDB container within the pod:
    ```bash
   podman run -d --pod abyss-social-sd-pod --name mongo mongo:latest
   ```
4. Run the container within the pod:
    ```bash
   podman run -d --pod abyss-social-sd-pod --name abyss-social-sd abyss-social-sd:mock
   ```

After executing these commands, the service will be running and accessible on port 5005.<br>
You can access it by navigating to [localhost:5005](http://localhost:5005) in your web browser to use the UI or send API requests to the endpoints.
