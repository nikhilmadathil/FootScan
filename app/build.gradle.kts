plugins {
    id("com.android.application")
}

android {
    namespace = "com.footscan.app"
    compileSdk = 36

    defaultConfig {
        applicationId = "com.footscan.app"
        minSdk = 24
        targetSdk = 36
        versionCode = 2
        versionName = "0.2.0-footscan"
    }

    buildTypes {
        release {
            isMinifyEnabled = false
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    androidResources {
        noCompress += "tflite"
    }
}

dependencies {
    implementation("com.google.ar:core:1.58.0")
    implementation("com.google.ai.edge.litert:litert:1.4.0")
}
