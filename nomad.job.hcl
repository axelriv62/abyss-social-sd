job "${CI_PROJECT_NAME}" {
  datacenters = ["iutlens"]

  group "abyss-social-sd" {
    network {
      port "app" {
        to = 5005
      }
      port "mongo" {
        to = 27017
      }
    }

    service {
      name = "abyss-social-sd"
      port = "app"
      check {
        type = "http"
        path = "/generate/get_progress"
        interval = "10s"
        timeout = "5s"
      }
    }

    task "app" {
      driver = "podman"
      config {
        image = "${IMAGE_NAME}:latest"
        ports = ["app"]
        env = [
          "FLASK_ENV=production",
          "MONGODB_URI=mongodb://mongo:27017/sae25"
        ]
      }
      resources {
        cpu    = 1000
        memory = 512
      }
    }

    task "mongo" {
      driver = "podman"
      config {
        image = "mongo:latest"
        ports = ["mongo"]
      }
      resources {
        cpu    = 1000
        memory = 512
      }
    }
  }
}
