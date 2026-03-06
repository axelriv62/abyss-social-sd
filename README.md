# Abyss Social - Stable Diffusion
*By LONGELIN Bylel, NOTTEAU Romain, RIVIERE Axel, TRIPOGNEZ Quentin (BUT3 APP)*

---

You can see the issues and the work done for them on [GitLab](https://gitlab.univ-artois.fr/abyss-social/stable-diffusion/-/issues?sort=created_date&state=all&first_page_size=20)

---

## Launch the service using Podman

To launch the service using Podman, follow the steps below:
1. Build the image using the provided ContainerFile:
   ```bash
   podman build -t abyss-social-sd:v1.0 --arch=amd64 -f Containerfile .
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
   podman run -d --pod abyss-social-sd-pod --name abyss-social-sd abyss-social-sd:v1.0
   ```
   
After executing these commands, the service will be running and accessible on port 5005.<br>
You can access it by navigating to [localhost:5005](http://localhost:5005) in your web browser to use the UI or send API requests to the endpoints.
