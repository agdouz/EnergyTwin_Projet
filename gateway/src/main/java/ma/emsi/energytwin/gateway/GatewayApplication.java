package ma.emsi.energytwin.gateway;

import org.apache.http.impl.client.CloseableHttpClient;
import org.apache.http.impl.client.HttpClients;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;
import org.springframework.context.annotation.Bean;
import org.springframework.http.HttpEntity;
import org.springframework.http.HttpHeaders;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.http.client.HttpComponentsClientHttpRequestFactory;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.client.RestTemplate;

/** Forecast gateway: receives the client request, forwards it to the FastAPI ai-inference service, returns the forecast. */
@SpringBootApplication
@RestController
@RequestMapping("/api")
public class GatewayApplication {

    @Value("${inference.url}")
    private String inferenceUrl;

    private final RestTemplate rest;

    public GatewayApplication() {
        CloseableHttpClient client = HttpClients.custom().setMaxConnTotal(256).setMaxConnPerRoute(256).build();
        this.rest = new RestTemplate(new HttpComponentsClientHttpRequestFactory(client));
    }

    public static void main(String[] args) {
        SpringApplication.run(GatewayApplication.class, args);
    }

    @GetMapping("/health")
    public ResponseEntity<String> health() {
        return rest.getForEntity(inferenceUrl + "/health", String.class);
    }

    @PostMapping(value = "/forecast", consumes = MediaType.APPLICATION_JSON_VALUE, produces = MediaType.APPLICATION_JSON_VALUE)
    public ResponseEntity<String> forecast(@RequestBody String body) {
        HttpHeaders h = new HttpHeaders();
        h.setContentType(MediaType.APPLICATION_JSON);
        return rest.postForEntity(inferenceUrl + "/predict", new HttpEntity<>(body, h), String.class);
    }
}
