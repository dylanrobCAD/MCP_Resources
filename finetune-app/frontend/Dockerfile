# Use an official node runtime as a parent image
FROM node:18-alpine

# Set the working directory in the container
WORKDIR /app

# Copy the package.json and package-lock.json
COPY package*.json ./

# Install any needed packages specified in package.json
RUN npm install

# Copy the rest of the application's code to the working directory
COPY . .

# Build the app
RUN npm run build

# Install serve to run the app
RUN npm install -g serve

# Command to run the app
CMD ["serve", "-s", "build"]
