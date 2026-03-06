# Abyss Social - Stable Diffusion
*By LONGELIN Bylel, NOTTEAU Romain, RIVIERE Axel, TRIPOGNEZ Quentin (BUT3 APP)*

---

## Management
You can see the issues and the work done for them on GitLab using this [link](https://gitlab.univ-artois.fr/abyss-social/stable-diffusion/-/issues?sort=created_date&state=all&first_page_size=20).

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
2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Start the application:
   ```bash
   python src/app.py
   ```

After executing these commands, the service will be running and accessible on port 5005.<br>
You can access it by navigating to [localhost:5005](http://localhost:5005) in your web browser to use the UI or send API requests to the endpoints.

---

## Launch the service using Podman (not fully working yet)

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
